"""Compare client-visible latency at three exact prompt lengths, one request at a time."""

import argparse
import json
import random
import secrets
import statistics
import tempfile
import time
from itertools import permutations
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from stream_batch_probe import URL, measure_stream


LENGTHS = (128, 512, 1536)
OUTPUT = 128
MODEL = "Qwen2.5-1.5B-Instruct"


def sample(length, prompt_seed):
    rng = random.Random(prompt_seed)
    # Synthetic ordinary vocabulary IDs, with distinct starting blocks across trials.
    ids = [rng.randrange(256, 8192) for _ in range(length)]
    payload = {
        "model": MODEL, "messages": [{"role": "user", "content": "Benchmark"}],
        "prompt_token_ids": ids, "max_tokens": OUTPUT, "min_tokens": OUTPUT,
        "ignore_eos": True, "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
    }
    request = Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=120) as response:
            return measure_stream(response, started)
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}: {exc.read(1500).decode(errors='replace')}") from exc


def run(parent, seed):
    directory = Path(tempfile.mkdtemp(prefix="length-", dir=parent))
    print(f"Results: {directory}", flush=True)
    settings = {"model": MODEL, "url": URL, "seed": seed, "client_concurrency": 1,
                "input_lengths": LENGTHS, "output_length": OUTPUT, "warmups_per_length": 1,
                "metric": "Median across six individual requests per length, warmups excluded."}
    (directory / "workload.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    groups = {n: [] for n in LENGTHS}
    orders = [LENGTHS, *permutations(LENGTHS)]
    with (directory / "requests.jsonl").open("x", encoding="utf-8") as out:
        for round_no, order in enumerate(orders):
            for length in order:
                prompt_seed = f"{seed}/{round_no}/{length}"
                row = {"round": round_no, "warmup": round_no == 0, "target_input": length, "prompt_seed": prompt_seed}
                try:
                    row.update(sample(length, prompt_seed))
                    if (row["prompt_tokens"], row["output_tokens"]) != (length, OUTPUT):
                        raise ValueError(f"API reported {row['prompt_tokens']} input / {row['output_tokens']} output; expected {length}/{OUTPUT}")
                except (OSError, ValueError) as exc:
                    row["error"] = str(exc)
                    raise
                finally:
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                if round_no:
                    groups[length].append(row)
            print("Warmup complete" if round_no == 0 else f"Round {round_no}/6 complete", flush=True)

    lines = ["Input_tokens  Output_tokens  TTFT_p50_ms  TPOT_p50_ms  E2E_p50_ms  Cached_input_max"]
    for length, rows in groups.items():
        metrics = [statistics.median(row[key] for row in rows) for key in ("ttft_ms", "tpot_ms", "end_to_end_ms")]
        cached = [row["cached_prompt_tokens"] for row in rows]
        max_cached = str(max(cached)) if all(isinstance(n, int) for n in cached) else "NA"
        lines.append(f"{length:12d}  {OUTPUT:13d}  {metrics[0]:11.2f}  {metrics[1]:11.2f}  {metrics[2]:10.2f}  {max_cached:>16}")
    summary = "\n".join(lines) + "\n"
    (directory / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_parent", type=Path)
    parser.add_argument("--seed", type=int, help="Replay the same workload on a freshly started service")
    args = parser.parse_args()
    try:
        run(args.result_parent, secrets.randbits(48) if args.seed is None else args.seed)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Experiment stopped: {exc}\n")
