import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((q / 100) * (len(ordered) - 1)))))
    return ordered[index]


async def request(session, url, model, prompt, max_tokens, request_id):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    start = time.perf_counter()
    try:
        async with session.post(url, json=payload) as response:
            text = await response.text()
            if response.status != 200:
                return {"request_id": request_id, "ok": False, "status": response.status, "error": text}
            data = json.loads(text)
            end = time.perf_counter()
            usage = data.get("usage", {})
            return {
                "request_id": request_id,
                "ok": True,
                "latency_s": end - start,
                "completion_tokens": usage.get("completion_tokens", 0),
                "prompt_tokens": usage.get("prompt_tokens", 0),
            }
    except Exception as exc:
        return {"request_id": request_id, "ok": False, "error": repr(exc)}


async def run(args):
    prompt = "请详细解释 GPU 推理服务中的显存、KV Cache 和动态批处理。\n" + ("请保持回答完整。\n" * args.prompt_repeats)
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    started = time.perf_counter()
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [request(session, args.url, args.model, prompt, args.max_tokens, i) for i in range(args.concurrency)]
        results = await asyncio.gather(*tasks)
    wall = time.perf_counter() - started

    successful = [item for item in results if item.get("ok")]
    latencies = [item["latency_s"] for item in successful]
    total_tokens = sum(item.get("completion_tokens", 0) for item in successful)
    summary = {
        "url": args.url,
        "model": args.model,
        "concurrency": args.concurrency,
        "prompt_repeats": args.prompt_repeats,
        "max_tokens": args.max_tokens,
        "requested": args.concurrency,
        "succeeded": len(successful),
        "success_rate": len(successful) / args.concurrency if args.concurrency else 0,
        "wall_time_s": wall,
        "total_completion_tokens": total_tokens,
        "throughput_tokens_per_s": total_tokens / wall if wall > 0 else 0,
        "latency_avg_s": sum(latencies) / len(latencies) if latencies else None,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "latency_p99_s": percentile(latencies, 99),
        "results": results,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", "-c", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt-repeats", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = asyncio.run(run(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
