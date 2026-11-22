#!/usr/bin/env python3
"""Paired prompt-level bootstrap of post-attack detection between two arms on the same prompts."""

import argparse
import json
import sys

import numpy as np


def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        regimes = {float(r["target_false_positive_rate"]): float(r["threshold"])
                   for r in row["detector"]["calibration"]["regimes"]}
        rows[row["metadata"]["prompt_id"]] = (row, regimes)
    return rows


def hits(row, threshold, channel, repeats):
    """Detections per prompt for one channel; attack errors and missing repeats count as misses."""
    channels = {c["name"]: c for c in (row.get("robustness") or {}).get("channels", [])}
    scores = (channels.get(channel) or {}).get("scores") or []
    return sum(1 for s in scores[:repeats] if s is not None and float(s) > threshold)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--output")
    args = parser.parse_args()
    a, b = load(args.a), load(args.b)
    if set(a) != set(b):
        sys.exit("Arms were not evaluated on the same prompts")
    prompts = sorted(a)
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(prompts), (args.bootstrap, len(prompts)))
    result = {"prompts": len(prompts), "repeats": args.repeats, "bootstrap": args.bootstrap,
              "seed": args.seed, "a": args.a, "b": args.b,
              "method": "paired percentile bootstrap over source prompts; repetitions kept together; score > threshold",
              "comparisons": []}
    channel_names = sorted({c["name"] for row, _ in a.values() for c in row["robustness"]["channels"]})
    for alpha in (0.01, 0.001):
        for channel in channel_names:
            ha = np.array([hits(a[p][0], a[p][1][alpha], channel, args.repeats) for p in prompts], float)
            hb = np.array([hits(b[p][0], b[p][1][alpha], channel, args.repeats) for p in prompts], float)
            denominator = len(prompts) * args.repeats
            diff = (ha[draws].sum(1) - hb[draws].sum(1)) / denominator
            result["comparisons"].append({
                "alpha": alpha, "channel": channel,
                "rate_a": ha.sum() / denominator, "rate_b": hb.sum() / denominator,
                "difference": (ha.sum() - hb.sum()) / denominator,
                "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
                "bootstrap_share_a_greater": float((diff > 0).mean()),
                "prompts_a_better": int((ha > hb).sum()), "prompts_b_better": int((hb > ha).sum()),
            })
    text = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
