"""Compare L40S service limits and restore the original TensorRT-LLM service."""

import argparse
import json
import random
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE = "trtllm-lab"
MODEL = "Qwen2.5-1.5B-Instruct"
LIMITS = ("max_batch_size", "max_seq_len", "max_num_tokens", "kv_cache_free_gpu_memory_fraction")
KV_BASELINE = dict(max_batch_size="4", max_seq_len="2048", max_num_tokens="2048",
                   kv_cache_free_gpu_memory_fraction="0.5")


def docker(*args, capture=True):
    result = subprocess.run(["sudo", "/usr/bin/docker", *args], text=True,
                            stdout=subprocess.PIPE if capture else None, check=True)
    return (result.stdout or "").strip()


def wait_ready(name, timeout=600, model=MODEL, base_url="http://127.0.0.1:8000"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if docker("inspect", "-f", "{{.State.Running}}", name) != "true":
            raise RuntimeError(f"{name} stopped. See sudo /usr/bin/docker logs --tail 60 {name}")
        try:
            with urlopen(base_url + "/v1/models", timeout=3) as response:
                if any(item.get("id") == model for item in json.load(response).get("data", [])):
                    return
        except (URLError, OSError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError(f"{name}: model was not ready within {timeout} seconds")


def create_args(original, image, candidate, key, previous, value):
    cmd = original["Config"]["Cmd"]
    if cmd[:2] != ["bash", "-lc"] or len(cmd) != 3:
        raise ValueError("The batch-4 startup command has changed.")
    pattern = rf"(?<!\S)--{re.escape(key)}(?:=|\s+){re.escape(previous)}(?!\S)"
    line, substitutions = re.subn(pattern, f"--{key} {value}", cmd[2])
    if substitutions != 1:
        raise ValueError(f"Expected one --{key} {previous} in the source command.")
    return clone_args(original, image, candidate, line)


def clone_args(original, image, candidate, line, *, publish="127.0.0.1:8000:8000"):
    config, host = original["Config"], original["HostConfig"]
    ports = host["PortBindings"].get("8000/tcp") or []
    if len(ports) != 1 or ports[0] != {"HostIp": "127.0.0.1", "HostPort": "8000"}:
        raise ValueError("The source binding for port 8000 has changed.")
    args = ["create", "--name", candidate, "--volumes-from", BASE,
            "--publish", publish, "--gpus", "all"]
    for flag, value in [("--runtime", host["Runtime"]), ("--ipc", host["IpcMode"]),
                        ("--network", host["NetworkMode"]), ("--workdir", config["WorkingDir"]),
                        ("--user", config["User"])]:
        if value and not (flag == "--network" and value == "default"):
            args.extend([flag, value])
    for limit in host.get("Ulimits") or []:
        args.extend(["--ulimit", f'{limit["Name"]}={limit["Soft"]}:{limit["Hard"]}'])
    for item in config.get("Env") or []:
        if item not in (image.get("Env") or []):
            args.extend(["--env", item])
    if config["Entrypoint"] != image["Entrypoint"]:
        raise ValueError("The source uses a custom image entrypoint.")
    return [*args, original["Image"], "bash", "-lc", line]


def live_limits(name):
    processes = docker("top", name, "-ww", "-eo", "pid,args")
    rows = [line for line in processes.splitlines() if "trtllm-serve" in line]
    for row in rows:
        matches = dict(re.findall(r"--([a-z_]+)[=\s]+([0-9.]+)(?=\s|$)", row))
        if all(key in matches for key in LIMITS):
            return {key: matches[key] for key in LIMITS}
    raise ValueError(f"Could not read the four running service limits for {name}.")


@contextmanager
def trial_service(root, key, value, prefix):
    original = json.loads(docker("inspect", BASE))[0]
    if original["HostConfig"]["AutoRemove"] or not original["State"]["Running"]:
        raise ValueError("Expected the running, restartable batch-4 lab container.")
    wait_ready(BASE, timeout=15)
    baseline = live_limits(BASE)
    if baseline["max_batch_size"] != "4":
        raise ValueError(f"Expected batch 4, got {baseline}")
    if key in ("kv_cache_free_gpu_memory_fraction", "max_seq_len") and baseline != KV_BASELINE:
        raise ValueError(f"Live limits differ from the measured KV baseline: {baseline}")
    image = json.loads(docker("image", "inspect", original["Image"]))[0]["Config"]
    directory = Path(tempfile.mkdtemp(dir=root, prefix=prefix))
    candidate = directory.name
    args = create_args(original, image, candidate, key, baseline[key], value)
    print(f"Result directory: {directory}\nTrial container: {candidate}", flush=True)
    docker(*args)
    print(f"Switching --{key} from {baseline[key]} to {value}. Keep this terminal open.", flush=True)
    try:
        docker("stop", BASE)
        docker("start", candidate)
        wait_ready(candidate)
        actual = live_limits(candidate)
        if actual != {**baseline, key: value}:
            raise ValueError(f"Unexpected live settings: {actual}")
        settings = "\n".join(f"--{key} {value}" for key, value in actual.items())
        print(settings, flush=True)
        (directory / "server-limits.txt").write_text(settings + "\n", encoding="utf-8")
        yield directory, candidate
    finally:
        print("Restoring the original batch-4 service...", flush=True)
        if docker("inspect", "-f", "{{.State.Running}}", candidate) == "true":
            docker("stop", candidate)
        if docker("inspect", "-f", "{{.State.Running}}", BASE) != "true":
            docker("start", BASE)
        wait_ready(BASE)
        if live_limits(BASE) != baseline:
            raise RuntimeError("The restored service limits differ from the original.")
        print("Batch 4 restored; model endpoint ready.", flush=True)


def run_trial(batch, root, probe):
    with trial_service(root, "max_batch_size", str(batch), f"stream-b{batch}-") as (directory, _):
        subprocess.run([sys.executable, str(probe), str(directory)], check=True)
    print(f"Summary: {directory / 'summary.txt'}", flush=True)


def run_fraction(fraction, root, probe, baseline_run):
    workload = json.loads((baseline_run / "workload.json").read_text(encoding="utf-8"))
    if (not isinstance(workload.get("seed"), int) or workload.get("model") != MODEL
            or workload.get("input_lengths") != [128, 512, 1536] or workload.get("output_length") != 128
            or workload.get("client_concurrency") != 1):
        raise ValueError(f"Incompatible baseline workload: {baseline_run}")
    with trial_service(root, "kv_cache_free_gpu_memory_fraction", fraction, f"kv-f{fraction}-") as (directory, name):
        (directory / "baseline-run.txt").write_text(str(baseline_run.resolve()) + "\n", encoding="utf-8")
        log = subprocess.run(["sudo", "/usr/bin/docker", "logs", name], check=True, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace").stdout
        capacity_lines = [line for line in log.splitlines() if any(word in line.lower() for word in
                          ("estimated max memory in kv cache", "max kv cache blocks per sequence",
                           "number of tokens per block", "for max tokens in paged kv cache"))]
        (directory / "kv-startup.txt").write_text("\n".join(capacity_lines) + "\n", encoding="utf-8")
        print("\n".join(capacity_lines) or f"No KV allocation lines found. Inspect docker logs {name}.", flush=True)
        print(f"Replaying prompts from {baseline_run}", flush=True)
        subprocess.run([sys.executable, str(probe), str(directory), "--seed", str(workload["seed"])], check=True)
    print(f"KV result directory: {directory}", flush=True)


def check_sequence(input_length, output_length, seed):
    rng = random.Random(f"{seed}/{input_length}/{output_length}")
    payload = {"model": MODEL, "messages": [{"role": "user", "content": "Benchmark"}],
               "prompt_token_ids": [rng.randrange(256, 8192) for _ in range(input_length)],
               "max_tokens": output_length, "ignore_eos": True, "temperature": 0, "stream": False}
    request = Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    status = "-"
    try:
        with urlopen(request, timeout=120) as response:
            status = response.status
            data = json.load(response)
    except HTTPError as exc:
        return {"http": exc.code, "error": exc.read(4000).decode(errors="replace")}
    except (OSError, HTTPException, ValueError) as exc:
        return {"http": status, "error": f"Could not read a complete response: {exc}"}
    choices = data.get("choices") or []
    if not choices:
        return {"http": status, "error": str(data)[:4000]}
    usage = data.get("usage") or {}
    return {"http": status, "input_used": usage.get("prompt_tokens"),
            "output_used": usage.get("completion_tokens"), "finish": choices[0].get("finish_reason")}


def record_sequence_cases(directory, limit, seed, reference):
    print("MaxSeq  Input  Requested  HTTP  ActualInput  ActualOutput  Finish/Error", flush=True)
    with (directory / f"seq-{limit}.jsonl").open("x", encoding="utf-8") as out:
        # End with a short request to verify generation still works after the boundary cases.
        for length, output in ((512, 128), (896, 128), (960, 128), (1536, 128), (64, 4)):
            row = check_sequence(length, output, seed)
            row.update(max_seq_len=limit, input_requested=length, output_requested=output, seed=seed)
            out.write(json.dumps(row) + "\n")
            out.flush()
            detail = " ".join(str(row.get("error") or row.get("finish") or "-").split())
            print(f"{limit:6}  {length:5}  {output:9}  {row['http']:4}  {str(row.get('input_used', '-')):>11}"
                  f"  {str(row.get('output_used', '-')):>12}  {detail[:200]}", flush=True)
            if reference or length in (512, 64):
                if (row.get("input_used"), row.get("output_used")) != (length, output):
                    raise RuntimeError(f"Control request did not complete as requested; see {out.name}")


def run_sequence_limit(limit, root):
    wait_ready(BASE, timeout=15)
    current = live_limits(BASE)
    if current != KV_BASELINE:
        raise ValueError(f"Expected the restored 2048-token service; got {current}")
    directory = Path(tempfile.mkdtemp(prefix="seq-comparison-", dir=root))
    print(f"Sequence comparison directory: {directory}", flush=True)
    seed = secrets.randbits(48)
    record_sequence_cases(directory, 2048, seed, reference=True)
    with trial_service(directory, "max_seq_len", str(limit), f"seq{limit}-"):
        record_sequence_cases(directory, limit, seed, reference=False)
    print(f"Sequence comparison saved: {directory}", flush=True)


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("batch", nargs="?", type=int, choices=[8, 16])
    mode.add_argument("--kv-fraction", choices=["0.25"], help="Compare this fraction against the 0.5 baseline")
    mode.add_argument("--max-seq-len", type=int, choices=[1024], help="Compare this sequence limit against 2048")
    parser.add_argument("--baseline-run", type=Path, help="Completed length-* directory used to replay the same prompts")
    args = parser.parse_args()
    if bool(args.baseline_run) != bool(args.kv_fraction):
        parser.error("--baseline-run is required with --kv-fraction and applies only to that experiment")
    root = Path.home() / "trtllm-lab"
    probe = Path(__file__).with_name("kv_length_probe.py" if args.kv_fraction else "stream_batch_probe.py")
    if args.max_seq_len is None and not probe.is_file():
        parser.exit(1, f"Missing {probe}\n")
    with (root / ".stream-trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another batch trial is running.\n")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        subprocess.run(["sudo", "-v"], check=True)
        if args.max_seq_len is not None:
            run_sequence_limit(args.max_seq_len, root)
        elif args.kv_fraction:
            run_fraction(args.kv_fraction, root, probe, args.baseline_run)
        else:
            run_trial(args.batch, root, probe)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
