import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tps", type=float, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--params-b", type=float, default=1.5)
    parser.add_argument("--peak-tflops", type=float, default=181.0)
    parser.add_argument("--bandwidth-gbps", type=float, default=864.0)
    parser.add_argument("--weight-bytes", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("roofline.png"))
    args = parser.parse_args()

    params = args.params_b * 1e9
    measured_tflops = args.tps * 2 * params / 1e12
    arithmetic_intensity = 2 * args.concurrency / args.weight_bytes
    ridge_point = args.peak_tflops * 1000 / args.bandwidth_gbps

    x = np.logspace(-1, 4, 300)
    memory_roof = args.bandwidth_gbps * x / 1000
    compute_roof = np.full_like(x, args.peak_tflops)
    roof = np.minimum(memory_roof, compute_roof)

    figure, axis = plt.subplots(figsize=(9, 6))
    axis.loglog(x, roof, color="crimson", label="hardware roofline")
    axis.loglog(arithmetic_intensity, measured_tflops, "o", color="navy", markersize=9, label="measured approximation")
    axis.axvline(ridge_point, color="gray", linestyle="--", label=f"ridge point={ridge_point:.1f}")
    axis.set_xlabel("arithmetic intensity (FLOPs/byte, approximate)")
    axis.set_ylabel("performance (TFLOPS, approximate)")
    axis.set_title("TensorRT-LLM Roofline Approximation")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)

    print({
        "measured_tflops": measured_tflops,
        "arithmetic_intensity": arithmetic_intensity,
        "ridge_point": ridge_point,
        "output": str(args.output),
    })


if __name__ == "__main__":
    main()
