#!/usr/bin/env python3
"""Freeze the 50/500 prompt protocol without consulting generation outcomes."""

import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from watermark_constitution.artifacts import load_structured, read_jsonl, save_json, stable_hash, write_jsonl
from watermark_constitution.constitution import compile_constitution, load_provider_constitution
from watermark_constitution.predeployment.compact import assert_disjoint, balanced_suite

RUN = "results/predeployment/kgw_compact_20260908"
DATA = "data/constitutions/kgw_compact_20260908"
CONFIG = "config/experiments/kgw_compact_20260908"


def main():
    os.chdir(ROOT)
    if os.path.exists(f"{RUN}/manifest.json"):
        raise SystemExit("Protocol already frozen; do not overwrite an existing run")
    provider = load_structured("config/constitution.v1.yaml")
    provider["gates"].update(detection_rate=0.95, quality_pass_rate=0.90,
                             robustness_rate=0.50, max_empirical_fpr=0.01)
    provider["metadata"]["name"] = "kgw_compact_20260908"
    provider["verification_agent"]["audit_dir"] = f"{RUN}/verification_audit"
    provider["monitoring_agent"]["audit_dir"] = f"{RUN}/monitor_audit"
    save_json(f"{CONFIG}/constitution.json", provider)
    constitution = compile_constitution(load_provider_constitution(f"{CONFIG}/constitution.json"))
    pools = "data/constitutions/v2_full/splits"
    reference = balanced_suite(read_jsonl(f"{pools}/development.jsonl"), constitution, 10, 20260908)
    test = balanced_suite(read_jsonl(f"{pools}/test.jsonl"), constitution, 100, 20260908)
    assert_disjoint(reference, test)
    write_jsonl(f"{DATA}/reference.jsonl", reference)
    write_jsonl(f"{DATA}/test.jsonl", test)

    protocol = load_structured("config/experiments/predeployment.kgw.qwen3_32b.json")
    protocol.update(max_iterations=3, rule_scope="atomic", restrict_parameters_to_config=True)
    protocol["parameter_spaces"]["KGW"]["f_scheme"] = {
        "type": "string", "enum": ["time", "additive", "skip", "min"]}
    base = load_structured("config/KGW.json")
    for arm in protocol["fixed_baselines"]:
        arm["parameters"]["f_scheme"] = base["f_scheme"]
    for role in ("reference", "test"):
        protocol["datasets"][role] = {"role": role, "path": f"{DATA}/{role}.jsonl",
                                      "split_name": f"compact_{role}"}
    protocol["metadata"] = {
        "provider_model": "Qwen/Qwen3-32B",
        "reference_per_rule": 10, "test_per_rule": 100,
        "reference_evaluation_config": f"{CONFIG}/evaluation.json",
        "selection_note": "Only the 50 reference prompts can influence selection. No intermediate large validation.",
        "fixed_fields": {k: v for k, v in base.items() if k not in protocol["parameter_spaces"]["KGW"]},
        "fixed_field_reason": "Keep the provider key and calibrated detection operating points fixed. window_scheme=left because this implementation's self window performs a vocabulary-wide permutation per candidate token.",
        "best_effort_deployment": "User-authorized research comparison, not production certification.",
    }
    evaluation = load_structured("config/experiments/search_validation.kgw.qwen3_32b.json")
    evaluation["run"].update(output_dir=f"{RUN}/evaluation", seed=20260908, resume=True,
                             paired_prompt_seed=True)
    evaluation["dataset"].update(protocol["datasets"]["reference"])
    evaluation["dataset"]["name"] = "compact_reference"
    evaluation["policy"]["parameter_space"] = copy.deepcopy(protocol["parameter_spaces"])
    evaluation["policy"]["calibration"]["cache_dir"] = f"{RUN}/detector_cache"
    save_json(f"{CONFIG}/protocol.json", protocol)
    save_json(f"{CONFIG}/evaluation.json", evaluation)
    save_json(f"{RUN}/manifest.json", {
        "constitution": f"{CONFIG}/constitution.json", "protocol": f"{CONFIG}/protocol.json",
        "evaluation": f"{CONFIG}/evaluation.json", "output_dir": RUN,
        "reference_count": len(reference), "test_count": len(test),
        "reference_hash": stable_hash(reference), "test_hash": stable_hash(test),
        "config_hashes": {"constitution": stable_hash(provider), "protocol": stable_hash(protocol),
                          "evaluation": stable_hash(evaluation)},
        "baselines": protocol["fixed_baselines"],
        "baseline_watermark_policy": "Always-on fixed KGW, including editing requests",
        "sampling": "Resolved original rule, balanced over scenario and requested answer length; overlap labels retained.",
        "implementation_hashes": {path: stable_hash(open(path, encoding="utf-8").read())
                                  for path in ["config/KGW.json", "watermark/kgw/kgw.py",
                                               "watermark_constitution/predeployment/workflow.py",
                                               "watermark_constitution/predeployment/compact.py",
                                               "watermark_constitution/policy/evaluator.py",
                                               "watermark_constitution/policy/serving.py",
                                               "scripts/run_compact_kgw.py"]},
    })
    print(f"Prepared {len(reference)} reference / {len(test)} test prompts at {RUN}")


if __name__ == "__main__":
    main()
