import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt-repeats", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for concurrency in args.concurrency:
        output = args.output_dir / f"stress_c{concurrency}.json"
        command = [
            sys.executable, str(Path(__file__).with_name("stress_test.py")),
            "--url", args.url, "--model", args.model,
            "--concurrency", str(concurrency),
            "--max-tokens", str(args.max_tokens),
            "--prompt-repeats", str(args.prompt_repeats),
            "--output", str(output),
        ]
        print("Running:", " ".join(command))
        subprocess.run(command, check=True)
        summaries.append(json.loads(output.read_text(encoding="utf-8")))

    sweep = {
        "url": args.url,
        "model": args.model,
        "concurrency": args.concurrency,
        "results": summaries,
    }
    output = args.output_dir / "sweep.json"
    output.write_text(json.dumps(sweep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved sweep results to {output}")


if __name__ == "__main__":
    main()
