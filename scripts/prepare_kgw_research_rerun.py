#!/usr/bin/env python3
"""Freeze a web-research KGW rerun using the previous run's experimental inputs."""

import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from watermark_constitution.artifacts import load_structured, read_jsonl, save_json, stable_hash, write_jsonl
from watermark_constitution.constitution import compile_constitution, load_provider_constitution
from watermark_constitution.predeployment.compact import assert_disjoint, balanced_suite

RUN_NAME = "kgw_web_research_20261005"
PREVIOUS = "kgw_paper_context_20261005"
RUN = f"results/predeployment/{RUN_NAME}"
DATA = f"data/constitutions/{RUN_NAME}"
CONFIG = f"config/experiments/{RUN_NAME}"
SEED = 20261005


def main():
    os.chdir(ROOT)
    if os.path.exists(f"{RUN}/manifest.json"):
        raise SystemExit("Protocol already frozen; do not overwrite an existing run")
    os.makedirs(RUN, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(CONFIG, exist_ok=True)

    provider = load_structured(f"config/experiments/{PREVIOUS}/constitution.json")
    provider["gates"].update(detection_rate=0.95, quality_pass_rate=0.90,
                             robustness_rate=0.50, max_empirical_fpr=0.01)
    provider["metadata"]["name"] = RUN_NAME
    provider["verification_agent"]["audit_dir"] = f"{RUN}/verification_audit"
    provider["verification_agent"]["research"] = load_structured(
        "config/experiments/verification_agent.web_research.json")["research"]
    provider["verification_agent"]["research"]["cache_dir"] = f"{RUN}/research"
    provider["monitoring_agent"].update(
        model="gpt-5.4-nano",
        reasoning_effort="high",
        audit_dir=f"{RUN}/monitor_audit",
    )
    save_json(f"{CONFIG}/constitution.json", provider)
    constitution = compile_constitution(load_provider_constitution(f"{CONFIG}/constitution.json"))

    reference = read_jsonl(f"data/constitutions/{PREVIOUS}/reference.jsonl")
    test = read_jsonl(f"data/constitutions/{PREVIOUS}/test.jsonl")
    assert_disjoint(reference, test)
    write_jsonl(f"{DATA}/reference.jsonl", reference)
    write_jsonl(f"{DATA}/test.jsonl", test)

    protocol = load_structured(f"config/experiments/{PREVIOUS}/protocol.json")
    protocol.update(max_iterations=5, rule_scope="atomic", restrict_parameters_to_config=True)
    for algorithm in protocol.get("algorithms", []):
        algorithm.pop("paper_paths", None)
    protocol["parameter_spaces"]["KGW"]["f_scheme"] = {
        "type": "string", "enum": ["time", "additive", "skip", "min"]}
    base = load_structured("config/KGW.json")
    for arm in protocol["fixed_baselines"]:
        arm["parameters"]["f_scheme"] = base["f_scheme"]
    for role in ("reference", "test"):
        protocol["datasets"][role] = {"role": role, "path": f"{DATA}/{role}.jsonl",
                                      "split_name": f"{RUN_NAME}_{role}"}
    protocol["metadata"] = {
        "provider_model": "Qwen/Qwen3-32B",
        "reference_per_rule": 10,
        "test_per_rule": 100,
        "reference_evaluation_config": f"{CONFIG}/evaluation.json",
        "selection_note": "Web-research KGW rerun. Only the 50 reference prompts can influence selection.",
        "fixed_fields": {k: v for k, v in base.items() if k not in protocol["parameter_spaces"]["KGW"]},
        "fixed_field_reason": "Keep provider key and calibrated detection operating points fixed; tune only provider-exposed KGW.json fields.",
        "best_effort_deployment": "User-authorized research comparison, not production certification.",
        "research_context": "Bounded web research with cached citations; no local paper context.",
        "monitoring_agent": "gpt-5.4-nano with high reasoning effort.",
    }

    evaluation = load_structured(f"config/experiments/{PREVIOUS}/evaluation.json")
    evaluation["run"].update(output_dir=f"{RUN}/evaluation", seed=SEED, resume=True,
                             paired_prompt_seed=True)
    evaluation["dataset"].update(protocol["datasets"]["reference"])
    evaluation["dataset"]["name"] = f"{RUN_NAME}_reference"
    evaluation["policy"]["parameter_space"] = copy.deepcopy(protocol["parameter_spaces"])
    evaluation["policy"]["calibration"]["cache_dir"] = f"{RUN}/detector_cache"
    save_json(f"{CONFIG}/protocol.json", protocol)
    save_json(f"{CONFIG}/evaluation.json", evaluation)

    tracked = [
        "config/KGW.json",
        "watermark/kgw/kgw.py",
        "watermark_constitution/agents.py",
        "watermark_constitution/research.py",
        "watermark_constitution/predeployment/source.py",
        "watermark_constitution/predeployment/workflow.py",
        "watermark_constitution/predeployment/compact.py",
        "watermark_constitution/policy/evaluator.py",
        "watermark_constitution/policy/serving.py",
        "scripts/run_compact_kgw.py",
    ]
    save_json(f"{RUN}/manifest.json", {
        "constitution": f"{CONFIG}/constitution.json",
        "protocol": f"{CONFIG}/protocol.json",
        "evaluation": f"{CONFIG}/evaluation.json",
        "output_dir": RUN,
        "reference_count": len(reference),
        "test_count": len(test),
        "reference_hash": stable_hash(reference),
        "test_hash": stable_hash(test),
        "config_hashes": {"constitution": stable_hash(provider), "protocol": stable_hash(protocol),
                          "evaluation": stable_hash(evaluation)},
        "baselines": protocol["fixed_baselines"],
        "baseline_watermark_policy": "Always-on fixed KGW, including editing requests",
        "sampling": "Resolved original rule, balanced over scenario and requested answer length; overlap labels retained.",
        "implementation_hashes": {path: stable_hash(open(path, encoding="utf-8").read()) for path in tracked},
    })
    print(f"Prepared {len(reference)} reference / {len(test)} test prompts at {RUN}")


if __name__ == "__main__":
    main()
