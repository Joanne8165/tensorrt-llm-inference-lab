"""Measure client-visible streaming latency for the existing Qwen concurrency workload."""

import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.client import HTTPException
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen


URL = "http://127.0.0.1:8000/v1/chat/completions"
PAYLOAD = {
    "model": "Qwen2.5-1.5B-Instruct",
    "messages": [{"role": "user", "content": "请详细解释 GPU 推理服务中的显存、KV Cache 和动态批处理。\n" + "请保持回答完整。\n" * 4}],
    "max_tokens": 128,
    "temperature": 0.0,
    "stream": True,
    "stream_options": {"include_usage": True},
}


def measure_stream(lines, started, expected_model=None, *, finish_http=False):
    first = last = None
    usage = {}
    finished = None
    lines = iter(lines)
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        arrived = time.perf_counter()
        data = line[5:].strip()
        if data == b"[DONE]":
            if finish_http:
                # The timing endpoint records the request after sending this SSE marker.
                # Allow the HTTP generator to finish. E2E still ends at the marker above.
                for _ in lines:
                    pass
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError(str(event["error"]))
        if expected_model is not None and "model" in event and event["model"] != expected_model:
            raise ValueError(f"Expected stream from {expected_model}, got {event['model']}")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("finish_reason"):
                finished = choice["finish_reason"]
            if (choice.get("delta") or {}).get("content"):
                if first is None:
                    first = arrived
                last = arrived
    else:
        raise ValueError("Stream ended before [DONE]")
    tokens = usage.get("completion_tokens")
    if first is None or not finished or not isinstance(tokens, int) or tokens < 1:
        raise ValueError(f"Missing text, finish_reason, or token count: {usage!r}")
    return {
        "start_s": started,
        "end_s": arrived,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_prompt_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "output_tokens": tokens,
        "finish_reason": finished,
        "ttft_ms": (first - started) * 1000,
        "tpot_ms": (last - first) * 1000 / (tokens - 1) if tokens > 1 else None,
        "end_to_end_ms": (arrived - started) * 1000,
    }


def send(gate, payload=PAYLOAD, url=URL, *, finish_http=False):
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    gate.wait(timeout=30)
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=120) as response:
            return measure_stream(response, started, payload["model"], finish_http=finish_http)
    except HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.read(1000).decode(errors='replace')}"}
    except (OSError, HTTPException, ValueError) as exc:
        return {"error": str(exc)}


def run_burst(concurrency, payload=PAYLOAD, url=URL, *, finish_http=False):
    gate = Barrier(concurrency)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        send_request = partial(send, payload=payload, url=url, finish_http=finish_http)
        return list(pool.map(send_request, [gate] * concurrency))


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def main(directory, *, model=None):
    directory.mkdir(parents=True, exist_ok=True)
    levels = [1, 2, 4, 8, 16, 32]
    # Paired precision trials require each arm to perform exactly the same number of decode steps.
    payload = PAYLOAD if model is None else {**PAYLOAD, "model": model, "ignore_eos": True}
    warmup_levels = [1] if model is None else [1, 4]
    settings = {
        "url": URL, "request": payload, "client_concurrency": levels,
        "repeats": 3, "warmup_requests": sum(warmup_levels),
        "summary": "Median of three trial statistics. Each trial is one simultaneous burst.",
    }
    with (directory / "workload.json").open("x", encoding="utf-8") as file:
        json.dump(settings, file, ensure_ascii=False, indent=2)
    warmup = [row for n in warmup_levels for row in run_burst(n, payload)]
    (directory / "warmup.json").write_text(json.dumps(warmup, indent=2), encoding="utf-8")
    for row in warmup:
        if "error" in row:
            raise RuntimeError(f"Warmup failed: {row['error']}")
        if model is not None and row["output_tokens"] != payload["max_tokens"]:
            raise ValueError(f"Warmup did not produce {payload['max_tokens']} output tokens")
    groups = {n: [] for n in levels}
    with (directory / "trials.jsonl").open("x", encoding="utf-8") as out:
        for repeat in range(3):
            for concurrency in levels[repeat:] + levels[:repeat]:
                rows = run_burst(concurrency, payload)
                out.write(json.dumps({"repeat": repeat + 1, "concurrency": concurrency, "requests": rows}) + "\n")
                out.flush()
                errors = [row["error"] for row in rows if "error" in row]
                if errors:
                    raise RuntimeError(f"C={concurrency}: {len(errors)} failed. First error: {errors[0]}")
                if model is not None and any(r["output_tokens"] != payload["max_tokens"] for r in rows):
                    raise ValueError(f"C={concurrency}: output length mismatch. Inspect {out.name}")
                elapsed = max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)
                tokens = sum(r["output_tokens"] for r in rows)
                tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
                if not tpots:
                    raise ValueError("All responses were one token; TPOT is undefined.")
                groups[concurrency].append((tokens / elapsed, p95([r["ttft_ms"] for r in rows]),
                                            statistics.median(tpots), p95([r["end_to_end_ms"] for r in rows])))
                print(f"Round {repeat + 1}, concurrency {concurrency}: {len(rows)} OK, {tokens} output tokens", flush=True)
    header = "Concurrency  output_tok/s  TTFT_p95_ms  TPOT_p50_ms  E2E_p95_ms"
    lines = [header]
    medians = {n: tuple(statistics.median(col) for col in zip(*trials)) for n, trials in groups.items()}
    for concurrency, values in medians.items():
        lines.append(f"{concurrency:11d}" + "".join(f"{v:13.2f}" for v in values))
    summary = "\n".join(lines) + "\n"
    (directory / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    return medians


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 stream_batch_probe.py NEW_RESULT_DIRECTORY")
    main(Path(sys.argv[1]))
