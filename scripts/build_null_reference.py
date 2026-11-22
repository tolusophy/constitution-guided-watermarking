#!/usr/bin/env python3
"""Materialize disjoint, length-matched natural-text D_0 splits."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watermark_constitution.artifacts import run_manifest, save_json, stable_hash, write_jsonl
from watermark_constitution.certification.bindings import tokenizer_identity
from watermark_constitution.reference import (
    assert_disjoint,
    partition_natural_texts,
    token_summary,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-32B")
    parser.add_argument("--min-tokens", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--calibration-count", type=int, default=5000)
    parser.add_argument("--held-out-count", type=int, default=5000)
    parser.add_argument("--quality-count", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main():
    from datasets import DatasetDict, load_from_disk
    from transformers import AutoTokenizer

    args = parse_args()
    dataset = load_from_disk(args.source)
    if isinstance(dataset, DatasetDict):
        dataset = dataset[args.source_split]
    texts = [str(value) for value in dataset[args.text_field]]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    lengths = []
    for start in range(0, len(texts), args.batch_size):
        encoded = tokenizer(
            texts[start:start + args.batch_size],
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        lengths.extend(len(item) for item in encoded)

    split_counts = {
        "calibration": args.calibration_count,
        "held_out": args.held_out_count,
        "quality": args.quality_count,
    }
    splits = partition_natural_texts(
        texts=texts,
        token_counts=lengths,
        split_counts=split_counts,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        seed=args.seed,
        source_name=os.path.basename(os.path.abspath(args.source)),
    )
    assert_disjoint(splits, "text_id")
    natural_dir = os.path.join(args.output_dir, "natural")
    for split, records in splits.items():
        write_jsonl(os.path.join(natural_dir, f"{split}.jsonl"), records)

    tokenizer_hash = stable_hash(
        tokenizer_identity({"model_name_or_path": args.tokenizer})
    )
    inputs = {
        "source_path": os.path.abspath(args.source),
        "source_fingerprint": getattr(dataset, "_fingerprint", None),
        "source_count": len(texts),
        "source_split": args.source_split,
        "text_field": args.text_field,
        "tokenizer": args.tokenizer,
        "tokenizer_hash": tokenizer_hash,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "split_counts": split_counts,
        "seed": args.seed,
    }
    artifact_id = stable_hash(
        {
            "inputs": inputs,
            "split_ids": {
                name: [record["text_id"] for record in records]
                for name, records in splits.items()
            },
        }
    )
    save_json(
        os.path.join(args.output_dir, "natural_manifest.json"),
        {
            **run_manifest("null_reference_natural", inputs),
            "artifact_id": artifact_id,
            "counts": {name: len(records) for name, records in splits.items()},
            "token_summaries": {
                name: token_summary(records) for name, records in splits.items()
            },
            "disjoint": True,
        },
    )
    print(f"Wrote {sum(len(value) for value in splits.values())} natural D_0 texts")
    print(f"artifact_id={artifact_id}")


if __name__ == "__main__":
    main()
