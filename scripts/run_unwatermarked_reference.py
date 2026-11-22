#!/usr/bin/env python3
"""Unwatermarked reference generations for the task-specific quality comparison (#6).

Generates all 500 test prompts of the main run without the watermark processor, using
the exact frozen inputs of kgw_paper_policy_20261015 (serving model, decoding, paired
per-prompt seeds, quality scorer). Watermarked arms (paper C-KGW, Fixed A/B, random
search) share these prompts and seeds, so every watermarked answer has a paired
unwatermarked answer. Robustness is not computed.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_compact_kgw as rc  # noqa: E402
from watermark_constitution.artifacts import load_structured, read_jsonl, save_json  # noqa: E402
from watermark_constitution.constitution import compile_constitution, load_provider_constitution  # noqa: E402

PARENT = "results/predeployment/kgw_paper_policy_20261015"
OUT = "results/predeployment/kgw_unwatermarked_20261016"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "reference"], default="test")
    split = parser.parse_args().split
    os.chdir(ROOT)
    manifest = load_structured(f"{PARENT}/manifest.json")
    protocol = rc.verify_inputs(manifest)
    constitution = compile_constitution(load_provider_constitution(manifest["constitution"]))
    evaluation = load_structured(manifest["evaluation"])
    assert not evaluation["policy"]["robustness"]["enabled"]
    binding = rc.build_dataset_binding(ROOT, protocol["datasets"][split], split)
    records = rc.prompt_records(evaluation, binding, constitution)
    expected = 500 if split == "test" else 50
    assert len(records) == expected
    # Parameters only bind the (unused) detector; apply=False disables the watermark processor.
    parameters = protocol["fixed_baselines"][1]["parameters"]
    result = rc.evaluate_group(evaluation, records, parameters, False, f"{OUT}/{split}/unwatermarked")
    rows = read_jsonl(result["evaluations_path"])
    assert len(rows) == expected and not any(r.get("watermark_applied") for r in rows)
    save_json(f"{OUT}/summary{'' if split == 'test' else '_reference'}.json", {
        "status": "COMPLETE", "parent_run": PARENT, "prompt_count": len(rows),
        "errors": sum("error" in r for r in rows), "evaluations_path": result["evaluations_path"],
        "quality_pass": sum(bool(r.get("quality", {}).get("accepted")) for r in rows),
    })
    print(f"Unwatermarked {split} answers complete: {len(rows)} prompts", flush=True)


if __name__ == "__main__":
    main()
