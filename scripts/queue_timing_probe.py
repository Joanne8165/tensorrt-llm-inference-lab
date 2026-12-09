"""Record client and engine timing for isolated concurrent bursts on a metrics-enabled server."""

import json
import math
import statistics
import time
from pathlib import Path
from urllib.request import urlopen

from stream_batch_probe import PAYLOAD, p95, run_burst


def fetch_completed(origin):
    # This endpoint returns completed requests and removes them from its server-side buffer.
    with urlopen(origin + "/perf_metrics", timeout=10) as response:
        records = json.load(response)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list from /perf_metrics; received {str(records)[:160]}")
    return records


def engine_interval(record, burst_s):
    fields = record["perf_metrics"]["timing_metrics"]
    stamps = [fields.get(key) for key in ("arrival_time", "first_scheduled_time", "first_token_time")]
    if not all(isinstance(t, (float, int)) and math.isfinite(t) and t > 0 for t in stamps):
        raise ValueError(f"Missing or invalid engine timestamps for request {record.get('request_id')}: {stamps}")
    arrival, scheduled, first = stamps
    # Some backends omit the last-token marker. It is optional for a first-token breakdown.
    last = fields.get("last_token_time")
    if last is None or last == 0:
        last = first
    # All differences use the engine's clock. A request must fit inside the measured burst.
    if not (isinstance(last, (int, float)) and math.isfinite(last) and arrival <= scheduled <= first <= last
            and first > arrival and last - arrival <= burst_s + 0.05):
        raise ValueError(f"Out-of-order or implausible engine timestamps: {stamps}; client burst {burst_s:.3f}s")
    before_ms = (scheduled - arrival) * 1000
    engine_ms = (first - arrival) * 1000
    return {"request_id": record["request_id"], "engine_ttft_ms": engine_ms,
            "before_schedule_ms": before_ms, "schedule_to_first_ms": (first - scheduled) * 1000,
            "before_schedule_pct": 100 * before_ms / engine_ms}


def measure_cohort(origin, path, concurrency, seen, previous_last, payload):
    evidence = {"concurrency": concurrency, "client": [], "server": []}
    try:
        evidence["preexisting"] = fetch_completed(origin)
        if evidence["preexisting"]:
            raise ValueError("Unexpected requests between bursts on the trial endpoint.")
        rows = run_burst(concurrency, payload, url=origin + "/v1/chat/completions", finish_http=True)
        evidence["client"] = rows
        for row in rows:
            if "error" in row:
                raise RuntimeError(f"Streaming request failed: {row['error']}")
            if (row["prompt_tokens"], row["output_tokens"]) != (68, 128):
                raise ValueError(f"Expected 68 input and 128 output tokens; got {row}")
        if len(rows) != concurrency:
            raise ValueError(f"Expected {concurrency} client results; received {len(rows)}")
        burst_s = max(row["end_s"] for row in rows) - min(row["start_s"] for row in rows)

        # The chat handler writes its metrics after yielding [DONE]. Keep all partial reads.
        records = evidence["server"]
        deadline = time.monotonic() + 10
        while len(records) < concurrency:
            records.extend(fetch_completed(origin))
            if len(records) >= concurrency or time.monotonic() >= deadline:
                break
            time.sleep(0.12)
        if len(records) != concurrency:
            raise RuntimeError(f"/perf_metrics returned {len(records)}/{concurrency} completed requests. "
                               "Check return_perf_metrics, perf_metrics_max_requests and the trial server log.")
        ids = {str(row["request_id"]) for row in records if row.get("request_id") is not None}
        if len(ids) != concurrency or ids.intersection(seen):
            raise ValueError("Unexpected missing or duplicate engine request IDs in the isolated trial.")
        derived = [engine_interval(row, burst_s) for row in records]
        timings = [row["perf_metrics"]["timing_metrics"] for row in records]
        if min(row["arrival_time"] for row in timings) < previous_last:
            raise ValueError("Engine records overlap an earlier completed burst.")
        seen.update(ids)
        # Choose one real request at the nearest-rank P95 of ENGINE first-token time.
        # Client and executor IDs have different meanings in this version's streaming API.
        rank = math.ceil(concurrency * 0.95) - 1
        tail = sorted(derived, key=lambda d: d["engine_ttft_ms"])[rank]
        stats = {"client_ttft_p95_ms": p95([r["ttft_ms"] for r in rows]),
                 "before_schedule_p95_ms": p95([r["before_schedule_ms"] for r in derived]),
                 "schedule_to_first_p95_ms": p95([r["schedule_to_first_ms"] for r in derived]),
                 "engine_p95_request": tail}
        evidence.update(derived_server_rows=derived, summary=stats)
        return stats, max(row.get("last_token_time") or row["first_token_time"] for row in timings)
    finally:
        with path.open("x", encoding="utf-8") as out:
            json.dump(evidence, out, ensure_ascii=False, indent=2)


def run_probe(directory: Path, base_url: str):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    origin = base_url.rstrip("/")
    payload = {**PAYLOAD, "ignore_eos": True}
    plan = [(1, "pilot-c1"), (4, "warmup-c4")]
    for round_no, levels in enumerate(((4, 32), (32, 4), (4, 32)), start=1):
        plan.extend((n, f"round-{round_no}-c{n}") for n in levels)
    initial = fetch_completed(origin)
    with (directory / "workload.json").open("x", encoding="utf-8") as out:
        json.dump({"origin": origin, "payload": payload, "bursts": plan,
                   "records_drained_before_pilot": initial}, out, ensure_ascii=False, indent=2)
    seen = set()
    previous_last = 0
    results = {4: [], 32: []}
    for index, (concurrency, label) in enumerate(plan):
        print(f"Measuring {label} ...", flush=True)
        stats, previous_last = measure_cohort(origin, directory / f"{label}.json", concurrency,
                                              seen, previous_last, payload)
        if index >= 2:
            results[concurrency].append((label, stats))
        print(f"{label}: {concurrency}/{concurrency} completed timing records", flush=True)

    lines = ["Queue timing comparison (ms; median of three per-burst P95s)",
             "   C   Client_TTFT   Engine_TTFT   Before_schedule   Schedule_to_first"]
    tail_lines = ["Matched stages of ONE actual engine-P95 request from the median engine-P95 round:"]
    for n, bursts in results.items():
        ordered = sorted(bursts, key=lambda b: b[1]["engine_p95_request"]["engine_ttft_ms"])
        label, representative = ordered[len(ordered) // 2]
        tail = representative["engine_p95_request"]
        client, before, after = (statistics.median(row[key] for _, row in bursts) for key in
                                 ("client_ttft_p95_ms", "before_schedule_p95_ms", "schedule_to_first_p95_ms"))
        lines.append(f"{n:4} {client:13.2f} {tail['engine_ttft_ms']:13.2f} {before:17.2f} {after:19.2f}")
        tail_lines.append(f"{label} request {tail['request_id']}: {tail['engine_ttft_ms']:.2f} ms = "
                          f"{tail['before_schedule_ms']:.2f} ms before first scheduling "
                          f"({tail['before_schedule_pct']:.1f}%) + {tail['schedule_to_first_ms']:.2f} ms from "
                          "first scheduling to first engine token.")
    text = "\n".join([*lines, *tail_lines, "Before_schedule includes work before the first scheduling decision.",
                      "Client and engine P95s are separate cohort statistics."]) + "\n"
    (directory / "summary.txt").write_text(text, encoding="utf-8")
    print(text, end="", flush=True)
