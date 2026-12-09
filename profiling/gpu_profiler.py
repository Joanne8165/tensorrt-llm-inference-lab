import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import pynvml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("gpu_log.csv"))
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.device)
    name = pynvml.nvmlDeviceGetName(handle)
    if isinstance(name, bytes):
        name = name.decode()
    print(f"Monitoring GPU {args.device}: {name}")

    try:
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "timestamp", "gpu_name", "memory_used_mb", "memory_total_mb",
                "gpu_util_pct", "memory_controller_util_pct", "power_w", "temperature_c"
            ])
            while True:
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                temperature = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                row = [
                    datetime.now().isoformat(timespec="seconds"), name,
                    round(memory.used / (1024 ** 2), 2),
                    round(memory.total / (1024 ** 2), 2),
                    utilization.gpu, utilization.memory,
                    round(power, 2), temperature,
                ]
                writer.writerow(row)
                stream.flush()
                print(
                    f"\r{row[0]} | VRAM {row[2]:.0f}/{row[3]:.0f} MB | "
                    f"GPU {row[4]}% | memory controller {row[5]}% | {row[6]}W",
                    end="", flush=True,
                )
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nProfiler stopped")
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
