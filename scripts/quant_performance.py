"""Compare the BF16 and FP8 results for the lab's fixed-length streaming workload."""

import json
from collections import Counter

from stream_batch_probe import main as stream_sweep


def measure(directory, model):
    print(f"Measuring {model}", flush=True)
    medians = stream_sweep(directory, model=model)
    prompt_lengths = set()
    cached = {}
    with (directory / "trials.jsonl").open(encoding="utf-8") as trials:
        for line in trials:
            burst = json.loads(line)
            counts = cached.setdefault(burst["concurrency"], Counter())
            for row in burst["requests"]:
                prompt_lengths.add(row["prompt_tokens"])
                counts[row["cached_prompt_tokens"]] += 1
    if len(prompt_lengths) != 1 or None in prompt_lengths:
        raise ValueError(f"Inconsistent or missing prompt length in {trials.name}")
    return medians, prompt_lengths.pop(), cached


def write_comparison(directory, baseline, candidate):
    bf, bf_input, bf_cache = baseline
    fp, fp_input, fp_cache = candidate
    if bf_input != fp_input or bf.keys() != fp.keys():
        raise ValueError(f"Different input lengths or concurrency levels. Inspect the trials in {directory}")
    lines = [f"Paired streaming comparison: {bf_input} input tokens, 128 output tokens per request",
             "   C  BF16_tok/s  FP8_tok/s  FP8/BF16  TTFT_P95_ms(B/F)   TPOT_P50_ms(B/F)   E2E_P95_ms(B/F)"]
    for n, (bt, bf_ttft, bf_tpot, bf_e2e) in bf.items():
        ft, fp_ttft, fp_tpot, fp_e2e = fp[n]
        lines.append(f"{n:4}  {bt:10.2f} {ft:10.2f} {ft / bt:8.3f}x"
                     f"  {bf_ttft:8.2f}/{fp_ttft:<8.2f} {bf_tpot:6.2f}/{fp_tpot:<6.2f}"
                     f"  {bf_e2e:8.2f}/{fp_e2e:<8.2f}")
    if any(None in counts for counts in (*bf_cache.values(), *fp_cache.values())):
        lines.append("Some cached-token counts were unavailable. Cache reuse may affect TTFT.")
    elif bf_cache != fp_cache:
        lines.append("Reported cached-token counts differ between models. This can affect TTFT.")
    else:
        lines.append("Reported cached-token distributions matched at each concurrency.")
    summary = "\n".join(lines) + "\n"
    (directory / "comparison.txt").write_text(summary, encoding="utf-8")
    print(summary, end="", flush=True)
