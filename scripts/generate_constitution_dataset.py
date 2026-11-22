#!/usr/bin/env python3
"""Generate, critique, revise, curate, and split constitutional prompts."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watermark_constitution.agents import build_json_agent
from watermark_constitution.artifacts import read_jsonl, save_json, utc_now, write_jsonl
from watermark_constitution.constitution import compile_constitution, load_provider_constitution
from watermark_constitution.scenarios.critic import ApplicabilityCritic
from watermark_constitution.scenarios.generator import ScenarioGenerator
from watermark_constitution.scenarios.overlap import (
    OverlapPairPlanner,
    active_overlap_pairs,
)
from watermark_constitution.scenarios.pipeline import DEFAULT_STRATA, ScenarioGenerationPipeline
from watermark_constitution.scenarios.reviser import ScenarioReviser
from watermark_constitution.scenarios.splits import sample_human_audit, split_scenarios


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--constitution", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count-per-rule-stratum", type=int, default=4)
    parser.add_argument("--strata", nargs="+", default=list(DEFAULT_STRATA))
    parser.add_argument("--max-revision-rounds", type=int, default=3)
    parser.add_argument("--max-generation-rounds", type=int, default=3)
    parser.add_argument("--generation-batch-size", type=int, default=10)
    parser.add_argument("--critic-workers", type=int, default=8)
    parser.add_argument("--min-confidence", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--audit-fraction", type=float, default=0.10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overlap-plan")
    parser.add_argument("--refresh-overlap-plan", action="store_true")
    parser.add_argument("--require-reviewed-overlap-plan", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    provider = load_provider_constitution(args.constitution)
    compiled = compile_constitution(provider)
    generator_cfg = provider.scenario_generator or provider.verification_agent
    critic_cfg = provider.applicability_critic or provider.verification_agent
    if not generator_cfg or not critic_cfg:
        raise ValueError("Scenario generator and applicability critic models are required")

    os.makedirs(args.output_dir, exist_ok=True)
    save_json(os.path.join(args.output_dir, "compiled_constitution.json"), compiled.to_dict())
    generator_agent = build_json_agent(generator_cfg)
    critic_agent = build_json_agent(critic_cfg)
    critic = ApplicabilityCritic(critic_agent)

    overlap_plan = None
    overlap_pairs = []
    overlap_plan_path = args.overlap_plan or os.path.join(
        args.output_dir, "overlap_plan.json"
    )
    if "overlap" in args.strata:
        if os.path.exists(overlap_plan_path) and not args.refresh_overlap_plan:
            with open(overlap_plan_path, encoding="utf-8") as handle:
                overlap_plan = json.load(handle)
        else:
            overlap_plan = OverlapPairPlanner(
                agent=generator_agent,
                critic=critic,
                min_confidence=args.min_confidence,
            ).plan(compiled)
            save_json(overlap_plan_path, overlap_plan)
        overlap_pairs = active_overlap_pairs(
            overlap_plan,
            compiled,
            require_human_review=args.require_reviewed_overlap_plan,
        )
    overlap_plan_id = overlap_plan.get("plan_id") if overlap_plan else None

    progress_path = os.path.join(args.output_dir, "progress.json")
    record_paths = {
        "raw": os.path.join(args.output_dir, "raw.jsonl"),
        "accepted": os.path.join(args.output_dir, "accepted.jsonl"),
        "rejected": os.path.join(args.output_dir, "rejected.jsonl"),
        "errors": os.path.join(args.output_dir, "errors.jsonl"),
    }
    initial_result = {name: [] for name in record_paths}
    if args.resume and os.path.exists(progress_path):
        with open(progress_path, encoding="utf-8") as handle:
            progress = json.load(handle)
        expected = {
            "constitution_version": compiled.version,
            "strata": list(args.strata),
            "count_per_rule_stratum": args.count_per_rule_stratum,
            "overlap_plan_id": overlap_plan_id,
        }
        for key, value in expected.items():
            if progress.get(key) != value:
                raise ValueError(
                    f"Cannot resume: {key} changed from {progress.get(key)!r} to {value!r}"
                )
        for name, path in record_paths.items():
            if os.path.exists(path):
                initial_result[name] = read_jsonl(path)

    def checkpoint(state, status="running"):
        for name, path in record_paths.items():
            write_jsonl(path, state.get(name, []))
        save_json(
            progress_path,
            {
                "status": status,
                "updated_at": utc_now(),
                "constitution_version": compiled.version,
                "strata": list(args.strata),
                "count_per_rule_stratum": args.count_per_rule_stratum,
                "max_generation_rounds": args.max_generation_rounds,
                "overlap_plan_id": overlap_plan_id,
                "counts": {
                    name: len(state.get(name, []))
                    for name in ("raw", "accepted", "rejected", "errors")
                },
                "deficits": state.get("deficits", []),
            },
        )

    checkpoint(initial_result)

    pipeline = ScenarioGenerationPipeline(
        generator=ScenarioGenerator(generator_agent),
        critic=critic,
        reviser=ScenarioReviser(critic_agent),
        max_revision_rounds=args.max_revision_rounds,
        max_generation_rounds=args.max_generation_rounds,
        min_confidence=args.min_confidence,
        generation_batch_size=args.generation_batch_size,
        critic_workers=args.critic_workers,
    )
    result = pipeline.run(
        constitution=compiled,
        count_per_rule_stratum=args.count_per_rule_stratum,
        strata=args.strata,
        overlap_pairs=overlap_pairs,
        initial_result=initial_result,
        progress_callback=checkpoint,
    )
    checkpoint(result)
    splits = split_scenarios(result["accepted"], seed=args.seed)
    audit = sample_human_audit(
        splits["test"], fraction=args.audit_fraction, seed=args.seed
    )

    for name, records in splits.items():
        write_jsonl(os.path.join(args.output_dir, "splits", f"{name}.jsonl"), records)
    write_jsonl(os.path.join(args.output_dir, "audits", "human_audit.jsonl"), audit)
    save_json(
        os.path.join(args.output_dir, "manifest.json"),
        {
            "constitution_version": compiled.version,
            "counts": {
                "raw": len(result["raw"]),
                "accepted": len(result["accepted"]),
                "rejected": len(result["rejected"]),
                "errors": len(result["errors"]),
                **{name: len(records) for name, records in splits.items()},
                "human_audit": len(audit),
            },
            "strata": args.strata,
            "count_per_rule_stratum": args.count_per_rule_stratum,
            "max_generation_rounds": args.max_generation_rounds,
            "generation_batch_size": args.generation_batch_size,
            "critic_workers": args.critic_workers,
            "overlap_plan_id": overlap_plan_id,
            "overlap_pair_count": len(overlap_pairs),
            "overlap_pairs": [
                {
                    "pair_id": pair["pair_id"],
                    "rule_ids": pair["rule_ids"],
                    "expected_precedence_rule_id": pair[
                        "expected_precedence_rule_id"
                    ],
                    "human_review_status": pair["human_review_status"],
                }
                for pair in overlap_pairs
            ],
            "deficits": result["deficits"],
            "seed": args.seed,
            "audit_fraction": args.audit_fraction,
            "generator": generator_cfg,
            "critic": critic_cfg,
        },
    )
    checkpoint(result, status="complete")


if __name__ == "__main__":
    main()
