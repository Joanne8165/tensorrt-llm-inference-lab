"""Repeat the existing burst benchmark and sample GPU activity for each trial."""

import argparse
import asyncio
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import stress_test

GPU_COLUMNS = (
    "memory.used", "memory.total", "utilization.gpu", "utilization.memory",
    "power.draw", "temperature.gpu",
)
CSV_COLUMNS = (
    "utc", "seconds_from_start", "phase", "memory_used_mib", "memory_total_mib",
    "gpu_active_pct", "gpu_memory_activity_pct", "power_w", "temperature_c",
)


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def gpu_sample(device):
    output = subprocess.run(
        ["nvidia-smi", "-i", device, "--query-gpu=" + ",".join(GPU_COLUMNS),
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=5,
    ).stdout
    values, = csv.reader(output.splitlines(), skipinitialspace=True)
    if len(values) != len(GPU_COLUMNS):
        raise RuntimeError(f"Unexpected nvidia-smi output: {output}")
    return values


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def measure(args, concurrency, gpu_csv):
    payload = argparse.Namespace(
        url=args.url, model=args.model, concurrency=concurrency,
        max_tokens=args.max_tokens, prompt_repeats=args.prompt_repeats, timeout=args.timeout,
    )
    done = asyncio.Event()
    with gpu_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        start = time.perf_counter()

        async def sample(phase):
            values = await asyncio.to_thread(gpu_sample, args.device)
            writer.writerow([
                datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                round(time.perf_counter() - start, 6), phase, *values,
            ])
            file.flush()

        await sample("before")
        start = time.perf_counter()
        start_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

        async def sample_while_running():
            while not done.is_set():
                await sample("during")
                try:
                    await asyncio.wait_for(done.wait(), args.interval)
                except TimeoutError:
                    pass

        sampler = asyncio.create_task(sample_while_running())
        try:
            result = await stress_test.run(payload)
            end = time.perf_counter()
            end_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        finally:
            done.set()
            await sampler
        await sample("after")

    result["measurement"] = {
        "start_utc": start_utc, "end_utc": end_utc, "window_s": end - start,
        "gpu_csv": gpu_csv.name,
    }
    result["expected_workload"] = result["succeeded"] == concurrency and all(
        row.get("prompt_tokens") == args.expected_prompt_tokens
        and row.get("completion_tokens") == args.max_tokens
        for row in result["results"]
    )
    return result


def summarize(args, trials):
    rows = []
    for concurrency in args.concurrency:
        group = [run for run in trials if run["concurrency"] == concurrency]
        comparable = [run for run in group if run["expected_workload"]]
        rows.append({
            "concurrency": concurrency,
            "total_trials": len(group),
            "comparable_trials": len(comparable),
            "median_throughput_tokens_per_s": median(
                run["throughput_tokens_per_s"] for run in comparable
            ) if comparable else None,
            "median_latency_avg_s": median(
                run["latency_avg_s"] for run in comparable
            ) if comparable else None,
            "median_trial_latency_p95_s": median(
                run["latency_p95_s"] for run in comparable
            ) if comparable else None,
        })
    write_json(args.output_dir / "summary.json", rows)


async def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {key: value for key, value in vars(args).items() if key != "output_dir"}
    metadata["note"] = "batch_size is a label. Set --max_batch_size when starting the service."
    write_json(args.output_dir / "settings.json", metadata)

    warmup = argparse.Namespace(
        url=args.url, model=args.model, concurrency=args.batch_size,
        max_tokens=args.max_tokens, prompt_repeats=args.prompt_repeats, timeout=args.timeout,
    )
    warmup_result = await stress_test.run(warmup)
    write_json(args.output_dir / "warmup.json", warmup_result)
    if warmup_result["succeeded"] != warmup_result["requested"]:
        raise SystemExit("Warmup failed. Check warmup.json and the service logs.")

    trials = []
    for repeat in range(1, args.repeats + 1):
        shift = (repeat - 1) % len(args.concurrency)
        levels = args.concurrency[shift:] + args.concurrency[:shift]
        for concurrency in levels:
            stem = f"c{concurrency:02d}-r{repeat:02d}"
            result = await measure(args, concurrency, args.output_dir / f"{stem}-gpu.csv")
            write_json(args.output_dir / f"{stem}.json", result)
            trials.append(result)
            summarize(args, trials)
            print(
                f"{stem}  {result['succeeded']}/{result['requested']} OK  "
                f"{result['throughput_tokens_per_s']:.2f} tokens/s  "
                f"fixed workload: {result['expected_workload']}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch-size", required=True, type=positive_int, help="actual server setting")
    parser.add_argument("--concurrency", type=positive_int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--prompt-repeats", type=positive_int, default=4)
    parser.add_argument("--expected-prompt-tokens", type=positive_int, default=68)
    parser.add_argument("--max-tokens", type=positive_int, default=128)
    parser.add_argument("--device", default="0")
    parser.add_argument("--interval", type=float, default=0.20)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.interval <= 0 or args.timeout <= 0:
        parser.error("sampling interval and request timeout must be positive")
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("concurrency settings must be unique")
    if args.output_dir.exists():
        parser.error("choose a new output directory to preserve previous runs")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
