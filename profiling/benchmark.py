import argparse
import json
import time
from pathlib import Path

import requests


def build_payload(model, prompt, max_tokens, stream):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }


def run_once(url, model, prompt, max_tokens, stream):
    start = time.perf_counter()
    response = requests.post(
        url,
        json=build_payload(model, prompt, max_tokens, stream),
        stream=stream,
        timeout=180,
    )
    response.raise_for_status()

    first_output = None
    output_text = []
    usage = {}

    if stream:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_text = raw_line[5:].strip()
            if data_text == "[DONE]":
                break
            data = json.loads(data_text)
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content") or ""
                if content and first_output is None:
                    first_output = time.perf_counter()
                output_text.append(content)
    else:
        data = response.json()
        usage = data.get("usage", {})
        for choice in data.get("choices", []):
            output_text.append(choice.get("message", {}).get("content", ""))
        first_output = time.perf_counter()

    end = time.perf_counter()
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = len(output_text)

    return {
        "ttft_ms": None if first_output is None else (first_output - start) * 1000,
        "latency_s": end - start,
        "completion_tokens": completion_tokens,
        "usage_is_exact": "completion_tokens" in usage,
        "stream": stream,
        "text_chars": sum(len(item) for item in output_text),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="请用三句话解释 GPU 和 CPU 的区别。")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = run_once(args.url, args.model, args.prompt, args.max_tokens, args.stream)
    result.update({"url": args.url, "model": args.model, "prompt_chars": len(args.prompt)})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
