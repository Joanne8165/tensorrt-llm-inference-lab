"""Prepare an offline exporter for the lab's Qwen checkpoint and restore its BF16 server."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from run_batch_trial import BASE, MODEL, docker, interrupted, live_limits, wait_ready


WHEEL = "transformers-4.56.2-py3-none-any.whl"
DIGEST = "79c03d0e85b26cb573c109ff9eafa96f3c8d4febfd8a0774e8bba32702dd6dde"
WHEEL_PATH = "70/26/2591b48412bde75e33bfd292034103ffe41743cacd03120e3242516cd143/" + WHEEL
FP8 = MODEL + "-FP8"


def wheel_for_export(root):
    wheel = root / WHEEL
    if wheel.is_file():
        if hashlib.sha256(wheel.read_bytes()).hexdigest() == DIGEST:
            return wheel
        raise ValueError(f"SHA-256 mismatch for {wheel}. Replace it with the PyPI wheel and retry.")
    origins = ("https://files.pythonhosted.org/packages/", "https://pypi.tuna.tsinghua.edu.cn/packages/")
    with tempfile.TemporaryDirectory(dir=root) as cache:
        download = Path(cache) / WHEEL
        for origin in origins:
            print(f"Fetching the 4.56.2 exporter dependency from {origin}", flush=True)
            result = subprocess.run(["curl", "-fLsS", "--connect-timeout", "6", "--max-time", "75",
                                     "--output", str(download), origin + WHEEL_PATH])
            if result.returncode == 0 and hashlib.sha256(download.read_bytes()).hexdigest() == DIGEST:
                download.replace(wheel)
                return wheel
    raise RuntimeError(f"Could not download the verified wheel. Place {WHEEL} in {root} and retry.")


def write_worker(destination):
    bundle = Path(sys.argv[0])
    if bundle.suffix == ".pyz":
        with ZipFile(bundle) as archive:
            source = archive.read("offline_fp8_export.py")
    else:
        source = Path(__file__).with_name("offline_fp8_export.py").read_bytes()
    destination.write_bytes(source)
    destination.chmod(0o644)


def export(root):
    original = json.loads(docker("inspect", BASE))[0]
    if original["HostConfig"]["AutoRemove"] or not original["State"]["Running"]:
        raise ValueError("Expected the running, restartable BF16 lab container.")
    wait_ready(BASE, timeout=20)
    original_limits = live_limits(BASE)
    wheel = wheel_for_export(root)
    directory = Path(tempfile.mkdtemp(prefix="quant-export-", dir=root))
    name = directory.name
    print(f"Run directory: {directory}", flush=True)
    write_worker(directory / "offline_fp8_export.py")
    # The numeric host UID owns exported files and may have no passwd entry in the image.
    offline_env = ("--env", "HF_HUB_OFFLINE=1", "--env", "TRANSFORMERS_OFFLINE=1",
                   "--env", "HF_HOME=/tmp/hf", "--env", "HOME=/tmp", "--env", "TOKENIZERS_PARALLELISM=false",
                   "--env", "LOGNAME=fp8-export", "--env", "USER=fp8-export",
                   "--env", "TORCHINDUCTOR_CACHE_DIR=/tmp/fp8-torchinductor")
    docker("create", "--name", name, "--network", "none", "--volumes-from", BASE + ":ro",
           "--mount", f"type=bind,source={directory},target=/output",
           "--mount", f"type=bind,source={wheel},target=/tmp/{WHEEL},readonly",
           "--user", f"{os.getuid()}:{os.getgid()}", "--runtime=nvidia", "--gpus", "all", "--ipc=host",
           *offline_env, original["Image"], "sleep", "infinity")
    restore = False
    try:
        docker("start", name)
        # Only this disposable container sees the isolated Transformers installation.
        docker("exec", name, "python3", "-m", "pip", "--disable-pip-version-check", "install",
               "--no-index", "--no-deps", "--target", "/tmp/fp8-python", f"/tmp/{WHEEL}", capture=False)
        # Keep any PYTHONPATH from the base image after the private package directory.
        python = ["exec", name, "sh", "-c",
                  'export PYTHONPATH="/tmp/fp8-python${PYTHONPATH:+:${PYTHONPATH}}"; exec python3 -u "$@"', "python3"]
        preflight = ("import getpass, os, tempfile; from pathlib import Path; "
                     "cache = Path(os.environ['TORCHINDUCTOR_CACHE_DIR']); cache.mkdir(exist_ok=True); "
                     "tempfile.TemporaryFile(dir=cache).close(); "
                     "print('Exporter identity:', getpass.getuser(), 'uid=', os.getuid(), 'cache=', cache); "
                     "import transformers, torch, modelopt.torch.quantization as q; "
                     "from modelopt.torch.export import export_hf_checkpoint; "
                     "from transformers import Qwen2ForCausalLM; "
                     "assert transformers.__version__ == '4.56.2' and transformers.__file__.startswith('/tmp/fp8-python/'); "
                     "assert q.FP8_DEFAULT_CFG and torch.cuda.is_available(); "
                     f"assert Path('/workspace/models/{MODEL}/config.json').is_file(); "
                     "print('Exporter ready:', transformers.__version__, torch.cuda.get_device_name(0))")
        docker(*python, "-c", preflight, capture=False)
        print("Temporarily stopping BF16 for calibration. Keep this terminal open.", flush=True)
        restore = True
        docker("stop", BASE)
        cmd = ["sudo", "/usr/bin/docker", *python, "/output/offline_fp8_export.py",
               "--source", f"/workspace/models/{MODEL}", "--output", f"/output/{FP8}"]
        with (directory / "export.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if process.wait() != 0:
                    raise RuntimeError(f"FP8 export failed. Inspect {log.name}")
        if not (directory / FP8 / "hf_quant_config.json").is_file():
            raise RuntimeError("The exporter exited without publishing the checked FP8 model.")
    finally:
        # The calibration worker must release its GPU memory before BF16 restarts.
        docker("stop", name)
        try:
            if restore:
                docker("start", BASE)
                wait_ready(BASE)
                if live_limits(BASE) != original_limits:
                    raise RuntimeError("Restored service limits differ from the recorded BF16 limits.")
                print("BF16 service restored; model endpoint ready.", flush=True)
        finally:
            docker("rm", name)
    print(f"Verified FP8 checkpoint: {directory / FP8}", flush=True)


def main():
    import fcntl

    root = Path.home() / "trtllm-lab"
    with (root / ".stream-trial.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another lab trial is running.")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        subprocess.run(["sudo", "-v"], check=True)
        export(root)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
