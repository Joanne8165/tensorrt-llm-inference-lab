import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("sweep.png"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    rows = data["results"]
    concurrency = [row["concurrency"] for row in rows]
    throughput = [row["throughput_tokens_per_s"] for row in rows]
    p95 = [row["latency_p95_s"] for row in rows]
    success = [row["success_rate"] * 100 for row in rows]

    figure, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
    axes[0].plot(concurrency, throughput, "o-", label="throughput")
    axes[0].set_ylabel("tokens/s")
    axes[0].set_title("TensorRT-LLM concurrency sweep")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(concurrency, p95, "o-", color="darkorange", label="P95 latency")
    axes[1].set_ylabel("seconds")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(concurrency, success, "o-", color="seagreen", label="success rate")
    axes[2].set_ylabel("percent")
    axes[2].set_xlabel("concurrency")
    axes[2].set_ylim(0, 105)
    axes[2].grid(True, alpha=0.3)

    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
