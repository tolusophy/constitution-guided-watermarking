#!/usr/bin/env python3
"""Empirically screen a frozen theory proposal without issuing certificates."""

import argparse
import copy
import os
import sys

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from watermark_constitution.artifacts import load_structured, run_manifest, save_json, stable_hash
from watermark_constitution.certification.evidence import evaluate_policy_row
from watermark_constitution.constitution import compile_constitution, load_provider_constitution
from watermark_constitution.constitution.schema import CompiledRule
from watermark_constitution.policy.evaluator import evaluate_policy_grid
from watermark_constitution.predeployment import validate_reference_evaluation_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--constitution", required=True)
    parser.add_argument("--evaluation-config", required=True)
    parser.add_argument("--theory-proposal", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def compiled_rule_from_contract(contract):
    """Discard profile metadata while preserving its composed gate contract."""
    return CompiledRule(
        rule_id=contract["rule_id"],
        rule_index=int(contract["rule_index"]),
        rule_text=contract["rule_text"],
        watermark_decision=contract["watermark_decision"],
        active_gates=list(contract["active_gates"]),
        gate_thresholds=dict(contract["gate_thresholds"]),
        active_objectives=list(contract["active_objectives"]),
        precedence=contract["precedence"],
        compiler_confidence=float(contract["compiler_confidence"]),
        compiler_notes=list(contract["compiler_notes"]),
        constitution_version=contract["constitution_version"],
    )


def main():
    args = parse_args()
    provider = load_provider_constitution(args.constitution)
    compiled = compile_constitution(provider)
    cfg = load_structured(args.evaluation_config)
    proposal_artifact = load_structured(args.theory_proposal)
    proposal = proposal_artifact.get("pending_proposal") or proposal_artifact
    if proposal.get("constitution_version") != compiled.version:
        raise ValueError("Theory proposal is bound to a different constitution version")
    reference_binding = validate_reference_evaluation_config(
        REPOSITORY_ROOT, proposal, cfg
    )
    candidates = [
        {
            "algorithm": item["algorithm"],
            "parameters": item["parameters"],
            "intended_rule_ids": item.get("intended_rule_ids") or [],
        }
        for item in proposal.get("candidate_batch") or []
    ]
    if not candidates:
        raise ValueError("Theory proposal contains no candidate configurations")

    cfg = copy.deepcopy(cfg)
    cfg.setdefault("dataset", {})["_rule_profile_map"] = copy.deepcopy(
        proposal.get("reference_profile_map") or {}
    )
    cfg["dataset"]["_rule_contracts"] = copy.deepcopy(
        proposal.get("rule_contracts") or {}
    )
    cfg.setdefault("policy", {})["candidates"] = candidates
    cfg["policy"]["certification_only"] = True
    cfg.setdefault("run", {})["name"] = "kgw_candidate_screening"
    cfg["run"]["output_dir"] = os.path.join(args.output_dir, "evaluation")
    summary = evaluate_policy_grid(cfg)

    gate_rows = []
    for row in summary["policy_table"]:
        if row.get("slice") != "rule":
            continue
        contract = (proposal.get("rule_contracts") or {}).get(row["rule_id"])
        rule = compiled_rule_from_contract(contract) if contract else compiled.rule_by_id(
            row["rule_id"]
        )
        evaluated = evaluate_policy_row(row, rule)
        gate_rows.append(
            {
                "candidate_id": stable_hash(
                    {"algorithm": row["algorithm"], "parameters": row.get("psi") or {}}
                ),
                "rule_id": rule.rule_id,
                "algorithm": row["algorithm"],
                "parameters": row.get("psi") or {},
                "variant_id": row.get("variant_id"),
                "evidence": evaluated["evidence"],
                "gate_result": evaluated["gate_result"],
            }
        )

    output = {
        "status": "SCREENING_COMPLETE",
        "iteration": int(proposal.get("iteration") or 1),
        "certificate_issued": False,
        "warning": (
            "Reference-set evidence is predeployment feedback, not held-out test evidence."
            if reference_binding
            else "Pilot screening evidence is not a deployment certificate."
        ),
        "manifest": run_manifest(
            "watermark_candidate_screening",
            {
                "constitution_version": compiled.version,
                "evaluation_config_hash": stable_hash(cfg),
                "theory_proposal_hash": stable_hash(proposal),
                "theory_iteration": int(proposal.get("iteration") or 1),
                "parent_proposal_hash": proposal.get("parent_proposal_hash"),
                "parent_screening_summary_hash": proposal.get(
                    "parent_screening_summary_hash"
                ),
                "candidate_count": len(candidates),
                "workflow_id": proposal.get("workflow_id"),
                "dataset_role": reference_binding.get("role"),
                "dataset_hash": reference_binding.get("sha256"),
                "dataset_sample_count": reference_binding.get("sample_count"),
            },
        ),
        "gate_rows": gate_rows,
        "passing_pairs": [
            {
                "candidate_id": row["candidate_id"],
                "rule_id": row["rule_id"],
                "algorithm": row["algorithm"],
                "parameters": row["parameters"],
            }
            for row in gate_rows
            if row["gate_result"]["passed"]
        ],
    }
    os.makedirs(args.output_dir, exist_ok=True)
    save_json(os.path.join(args.output_dir, "screening_summary.json"), output)
    print(
        f"status={output['status']} rows={len(gate_rows)} "
        f"passing_pairs={len(output['passing_pairs'])}"
    )


if __name__ == "__main__":
    main()
