"""Serve the exported FP8 model for a six-answer or fixed-length streaming comparison."""

import argparse
import json
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

from quant_reference import CASES, answer_rows, normalized
from run_batch_trial import BASE, KV_BASELINE, MODEL, clone_args, docker, interrupted, live_limits, wait_ready


def read_reference(path):
    answers = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            key = row["case"]
            if key in answers:
                raise ValueError(f"Duplicate case {key} in {path}")
            answers[key] = row
    if set(answers) != {key for key, _, _ in CASES}:
        raise ValueError(f"Expected the six BF16 answers in {path}")
    for key, prompt, expected in CASES:
        row = answers[key]
        if (row["prompt"], row["expected"]) != (prompt, expected):
            raise ValueError(f"BF16 test case changed: {key}")
        if row["match"] != (normalized(row["answer"]) == normalized(expected)):
            raise ValueError(f"Inconsistent BF16 score: {key}")
    return answers


def compare(directory, model, reference):
    fp8_score = 0
    print(f"FP8 endpoint ready: {model}", flush=True)
    with (directory / "answers.jsonl").open("x", encoding="utf-8") as out:
        for row in answer_rows(model):
            key = row["case"]
            old = reference[key]
            record = {"case": key, "bf16": old, "fp8": row}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            fp8_score += int(row["match"])
            print(f"{key}  BF16={old['answer']!r}  FP8={row['answer']!r}  expected={row['expected']!r}", flush=True)
    bf16_score = sum(row["match"] for row in reference.values())
    summary = f"Six-case result: BF16 {bf16_score}/{len(CASES)}, FP8 {fp8_score}/{len(CASES)}"
    (directory / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)


def run(root, checkpoint, reference_path):
    root = root.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    reference = read_reference(reference_path) if reference_path is not None else None
    quant = json.loads((checkpoint / "hf_quant_config.json").read_text())["quantization"]
    if quant.get("quant_algo") != "FP8" or quant.get("kv_cache_quant_algo") is not None:
        raise ValueError(f"Unexpected quantization settings: {quant}")
    if checkpoint.name == MODEL:
        raise ValueError("Choose the exported FP8 directory with its own model ID.")
    original = json.loads(docker("inspect", BASE))[0]
    if original["HostConfig"]["AutoRemove"] or not original["State"]["Running"]:
        raise ValueError("Expected the running, restartable BF16 container.")
    if not any(m["Destination"] == "/workspace" and Path(m["Source"]).resolve() == root for m in original["Mounts"]):
        raise ValueError(f"The BF16 service does not mount {root} on /workspace.")
    container_path = PurePosixPath("/workspace", *checkpoint.relative_to(root).parts)
    docker("exec", BASE, "test", "-r", str(container_path / "hf_quant_config.json"))
    wait_ready(BASE, timeout=20)
    limits = live_limits(BASE)
    if limits != KV_BASELINE:
        raise ValueError(f"Expected the original batch-4 experiment limits, found {limits}")
    args = original["Config"]["Cmd"]
    if len(args) != 3 or args[:2] != ["bash", "-lc"]:
        raise ValueError("The BF16 service command has changed.")
    source = re.escape(f"/workspace/models/{MODEL}")
    line, count = re.subn(rf"(?<!\S){source}(?!\S)", lambda _: shlex.quote(str(container_path)), args[2])
    if count != 1:
        raise ValueError("Could not identify the original local checkpoint in the service command.")
    image = json.loads(docker("image", "inspect", original["Image"]))[0]["Config"]
    prefix = "quant-quality-" if reference is not None else "quant-perf-"
    directory = Path(tempfile.mkdtemp(dir=root, prefix=prefix))
    name = directory.name
    metadata = {"image": original["Image"], "checkpoint": str(checkpoint), "quantization": quant,
                "limits": limits, "serve_command": line, "baseline_serve_command": args[2]}
    if reference is not None:
        metadata.update(reference=str(reference_path.resolve()), temperature=0, max_tokens=48, stream=False)
    else:
        metadata.update(order=["BF16", "FP8"], temperature=0, max_tokens=128, stream=True, ignore_eos=True)
    (directory / "trial.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Result directory: {directory}", flush=True)
    if reference is None:
        from quant_performance import measure, write_comparison
        baseline = measure(directory / "bf16", MODEL)
    docker(*clone_args(original, image, name, line))
    log_path = directory / "fp8-server.log"
    try:
        print("Switching from BF16 to FP8. Keep this terminal open.", flush=True)
        docker("stop", BASE)
        docker("start", name)
        wait_ready(name, model=checkpoint.name)
        if live_limits(name) != limits:
            raise ValueError("The FP8 service limits differ from the BF16 baseline.")
        if reference is not None:
            compare(directory, checkpoint.name, reference)
        else:
            candidate = measure(directory / "fp8", checkpoint.name)
            write_comparison(directory, baseline, candidate)
    finally:
        try:
            with log_path.open("wb") as log:
                subprocess.run(["sudo", "/usr/bin/docker", "logs", name], stdout=log, stderr=subprocess.STDOUT,
                               check=True)
        finally:
            print(f"FP8 service log: {log_path}\nRestoring BF16...", flush=True)
            if docker("inspect", "-f", "{{.State.Running}}", name) == "true":
                docker("stop", name)
            if docker("inspect", "-f", "{{.State.Running}}", BASE) != "true":
                docker("start", BASE)
            wait_ready(BASE)
            if live_limits(BASE) != limits:
                raise RuntimeError("Restored BF16 service limits differ from its original settings.")
            print("BF16 service restored; model endpoint ready.", flush=True)
            docker("rm", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path, help="BF16 six-case reference.txt")
    mode.add_argument("--benchmark", action="store_true", help="Run fresh matched BF16 and FP8 streaming sweeps")
    args = parser.parse_args()
    import fcntl

    root = Path.home() / "trtllm-lab"
    with (root / ".stream-trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        subprocess.run(["sudo", "-v"], check=True)
        run(root, args.checkpoint, args.reference)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
