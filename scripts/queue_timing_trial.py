"""Measure first-token waiting on the lab's BF16 service with TensorRT-LLM request timings."""

import argparse
import json
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from queue_timing_probe import run_probe
from run_batch_trial import BASE, KV_BASELINE, MODEL, clone_args, docker, interrupted, live_limits, wait_ready


def run_trial(root):
    original = json.loads(docker("inspect", BASE))[0]
    if not original["State"]["Running"] or original["HostConfig"]["AutoRemove"]:
        raise ValueError("Expected the running, restartable BF16 lab service.")
    args = original["Config"]["Cmd"]
    if len(args) != 3 or args[:2] != ["bash", "-lc"]:
        raise ValueError("The BF16 service startup command has changed.")
    parts = shlex.split(args[2])
    if (parts[parts.index("trtllm-serve") + 1] != f"/workspace/models/{MODEL}"
            or parts[parts.index("--backend") + 1] != "pytorch"
            or any(p.partition("=")[0] in {"--config", "--extra_llm_api_options"} for p in parts)):
        raise ValueError("Expected the original BF16 PyTorch command with its four explicit limits.")
    wait_ready(BASE, timeout=20)
    limits = live_limits(BASE)
    if limits != KV_BASELINE:
        raise ValueError(f"Expected the measured batch-4 baseline, got {limits}")

    image = json.loads(docker("image", "inspect", original["Image"]))[0]["Config"]
    directory = Path(tempfile.mkdtemp(prefix="queue-timing-", dir=root))
    config = directory / "timing.yaml"
    config.write_text("return_perf_metrics: true\nperf_metrics_max_requests: 256\n", encoding="utf-8")
    config.chmod(0o644)
    mounted_config = "/tmp/lab-queue-timing.yaml"
    command = args[2] + " --config " + mounted_config
    create = clone_args(original, image, directory.name, command, publish="127.0.0.1::8000")
    create[1:1] = ["--no-healthcheck", "--mount", f"type=bind,source={config},target={mounted_config},readonly"]
    print(f"Result directory: {directory}", flush=True)
    candidate = docker(*create)
    try:
        print("Temporarily stopping BF16. Keep this terminal open.", flush=True)
        docker("stop", BASE)
        docker("start", candidate)
        binding = docker("port", candidate, "8000/tcp")
        if not re.fullmatch(r"127\.0\.0\.1:\d+", binding):
            raise ValueError(f"Unexpected trial port: {binding}")
        base_url = "http://" + binding
        wait_ready(candidate, base_url=base_url)
        if live_limits(candidate) != limits:
            raise ValueError("Instrumented service settings differ from the original.")
        metadata = {"image_id": original["Image"], "image": original["Config"]["Image"],
                    "model": MODEL, "base_url": base_url, "limits": limits, "command": command}
        (directory / "service.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Instrumented BF16 endpoint ready: {base_url}", flush=True)
        run_probe(directory, base_url)
    finally:
        log_path = directory / "server.log"
        print(f"Saving {log_path} and restoring the original BF16 service...", flush=True)
        try:
            with log_path.open("wb") as log:
                subprocess.run(["sudo", "/usr/bin/docker", "logs", candidate], stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        finally:
            try:
                # Only remove the disposable service created above, using its exact container ID.
                docker("rm", "-f", candidate)
            finally:
                if docker("inspect", "-f", "{{.State.Running}}", BASE) != "true":
                    docker("start", BASE)
                wait_ready(BASE)
                if live_limits(BASE) != limits:
                    raise RuntimeError("Restored BF16 settings differ from the original service.")
                print("BF16 service restored; model endpoint ready.", flush=True)
    print(f"Queue timing results: {directory}", flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    import fcntl

    root = Path.home() / "trtllm-lab"
    with (root / ".stream-trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another lab experiment is using the GPU.")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        subprocess.run(["sudo", "-v"], check=True)
        run_trial(root)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted.")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
