#!/usr/bin/env python3
"""Freeze the ICLR 2027 rebuttal suite with a small, local-only verification agent (2026-11-09).

Same serving model, prompts, gates, attacks, and five-round budget as rebuttal_1b_20261107
(prepare_rebuttal_1b.py), which was stopped for API cost. Changes:
  agent       gpt-5.4-mini (medium reasoning), no web research: the agent reads only the bundled
              implementation, configuration, papers (now including SynthID, Nature 2024), and the
              legal parameter domains. The unchanging source bundle is serialized first so that
              prompt caching applies to every call after a search's first.
  judge       task-quality judge gpt-5.4-nano (was gpt-5.4-mini), with an audit log for cost.
  domains     bounded parameter domains (BOUNDS; gamma 0.25-0.5: larger green lists raise false positives
              on human text and green-list collisions), shared by the agent, random search, Bayesian
              optimization, and the heuristic baseline.
  reuse       unwatermarked answers and detector calibration cache from rebuttal_1b_20261107
              (they involve neither the agent nor the judge).
"""
import copy
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from prepare_rebuttal_1b import ALGORITHMS as PREVIOUS_ALGORITHMS, GENERATOR, MODEL, PARENT
from watermark_constitution.artifacts import load_structured, read_jsonl, save_json, stable_hash
from watermark_constitution.constitution import compile_constitution, load_provider_constitution

SUITE = os.environ.get("REBUTTAL_SUITE", "rebuttal_1b_20261109")
PREVIOUS = "rebuttal_1b_20261107"
AGENT = {"model": "gpt-5.4-mini", "reasoning_effort": "medium", "max_new_tokens": 65536}
JUDGE = {"model": "gpt-5.4-nano", "reasoning_effort": "medium"}
# Task-accuracy thresholds calibrated on Qwen3-1.7B with the gpt-5.4-nano judge (rebuttal_suite.py
# null_samples + calibrate_task_gate): per rule, the largest threshold at which an independent
# unwatermarked answer (a no-damage "watermark") passes the 10-prompt gate with probability >= 0.85.
CALIBRATION = "results/predeployment/rebuttal_1b_smoke_20261109/base/null_samples"
BOUNDS = {
    "KGW": {"delta": {"minimum": 1, "maximum": 10, "type": "integer"},
            "f_scheme": {"enum": ["time", "additive", "skip", "min"], "type": "string"},
            "gamma": {"minimum": 0.25, "maximum": 0.5, "type": "float"},
            "prefix_length": {"minimum": 1, "maximum": 4, "type": "integer"}},
    "Unigram": {"delta": {"minimum": 0.5, "maximum": 10.0, "type": "float"},
                "gamma": {"minimum": 0.25, "maximum": 0.5, "type": "float"}},
    "SynthID": PREVIOUS_ALGORITHMS["SynthID"]["space"],
}
ALGORITHMS = copy.deepcopy(PREVIOUS_ALGORITHMS)
for name in ALGORITHMS:
    ALGORITHMS[name]["space"] = BOUNDS[name]
ALGORITHMS["SynthID"]["paper_paths"] = ["watermark/synthid/papers/nature_2024/paper.txt"]


def protocol_for(algorithms, parent_protocol, config_dir):
    protocol = copy.deepcopy(parent_protocol)
    protocol["algorithms"] = [{"name": a, **{k: ALGORITHMS[a][k] for k in ("config_paths", "source_paths", "paper_paths")}}
                              for a in algorithms]
    protocol["parameter_spaces"] = {a: ALGORITHMS[a]["space"] for a in algorithms}
    protocol["metadata"] = {**parent_protocol.get("metadata", {}), "parent_run": PARENT, "suite": SUITE,
                            "serving_model": MODEL, "reference_evaluation_config": f"{config_dir}/evaluation.json",
                            "selection_note": "Rebuttal suite. Only the 50 reference prompts can influence selection.",
                            "algorithm_pool": algorithms}
    return protocol


def main():
    os.chdir(ROOT)
    parent = load_structured(f"results/predeployment/{PARENT}/manifest.json")
    gate = load_structured("config/experiments/task_quality_gate.json")
    parent_protocol = load_structured(f"config/experiments/{PARENT}/protocol.json")
    for role in ("reference", "test"):
        assert stable_hash(read_jsonl(parent_protocol["datasets"][role]["path"])) == parent[f"{role}_hash"], role
    calibration = load_structured(f"{CALIBRATION}/task_gate_calibration.json")
    task_gate_by_rule = calibration["calibrated_threshold_by_rule"]
    previous_unwm = f"results/predeployment/{PREVIOUS}/base/unwatermarked"
    for split in ("reference", "test"):
        assert os.path.exists(f"{previous_unwm}/{split}/evaluations.jsonl"), split
    runs = {"base": list(ALGORITHMS)}
    runs.update({f"agent_multi_s{s}": list(ALGORITHMS) for s in (1, 2, 3)})
    runs.update({f"agent_kgw_s{s}": ["KGW"] for s in (1, 2, 3)})
    for name, algorithms in runs.items():
        run, config = f"results/predeployment/{SUITE}/{name}", f"config/experiments/{SUITE}/{name}"
        if os.path.exists(f"{run}/manifest.json"):
            print(f"{name}: already frozen")
            continue
        os.makedirs(run, exist_ok=True)
        os.makedirs(config, exist_ok=True)
        provider = load_structured(f"config/experiments/{PARENT}/constitution.json")
        provider["metadata"]["name"] = f"{SUITE}/{name}"
        provider["watermarks"] = algorithms
        provider["gates"].update(gate["provider_gates"], fpr_gate_test="binomial")
        provider["gates"]["task_accuracy"] = min(task_gate_by_rule.values())
        for rule in provider["rules"]:
            if rule["id"] in task_gate_by_rule:
                rule["gate_overrides"] = {"task_accuracy": task_gate_by_rule[rule["id"]]}
        provider["verification_agent"].update(**AGENT, audit_dir=f"{run}/verification_audit",
                                              cache_prefix_keys=["watermark_source"],
                                              prompt_cache_key=f"{SUITE}/{name}")
        provider["verification_agent"]["research"] = {"enabled": False}
        provider["monitoring_agent"].update(model="gpt-5.4-nano", reasoning_effort="high", audit_dir=f"{run}/monitor_audit")
        save_json(f"{config}/constitution.json", provider)
        compile_constitution(load_provider_constitution(f"{config}/constitution.json"))
        protocol = protocol_for(algorithms, parent_protocol, config)
        evaluation = load_structured(f"config/experiments/{PARENT}/evaluation.json")
        evaluation["generator"] = copy.deepcopy(GENERATOR)
        evaluation["policy"]["quality"]["device_map"] = "auto"
        evaluation["run"].update(name=f"{SUITE}/{name}", output_dir=f"{run}/evaluation")
        evaluation["watermark"] = {"algorithms": algorithms,
                                   "config_paths": {a: ALGORITHMS[a]["config_paths"][0] for a in algorithms}}
        evaluation["policy"]["parameter_space"] = copy.deepcopy(protocol["parameter_spaces"])
        # Null calibration involves neither the agent nor the judge: reuse the previous suite's cache.
        evaluation["policy"]["calibration"]["cache_dir"] = f"results/predeployment/{PREVIOUS}/detector_cache"
        evaluation["policy"]["calibration"]["score_direction"] = {a: "high" for a in algorithms}
        evaluation["policy"]["robustness"].update(enabled=True, single_card=True)
        task = copy.deepcopy(gate["policy_task_quality"])
        task["judge"].update(**JUDGE, audit_dir=f"{run}/judge_audit")
        task["unwatermarked_answers"] = [f"{previous_unwm}/reference/evaluations.jsonl",
                                         f"{previous_unwm}/test/evaluations.jsonl"]
        evaluation["policy"]["task_quality"] = task
        save_json(f"{config}/protocol.json", protocol)
        save_json(f"{config}/evaluation.json", evaluation)
        tracked = sorted({p for a in algorithms for k in ("config_paths", "source_paths", "paper_paths") for p in ALGORITHMS[a][k]}
                         | {"watermark_constitution/agents.py", "watermark_constitution/research.py",
                            "watermark_constitution/predeployment/workflow.py", "watermark_constitution/policy/evaluator.py",
                            "watermark_constitution/policy/serving.py", "watermark_constitution/certification/statistics.py",
                            "watermark_constitution/objectives/task_quality.py", "scripts/run_compact_kgw.py",
                            "scripts/rebuttal_suite.py", "watermark_constitution/constitution/schema.py",
                            "watermark_constitution/constitution/compiler.py"})
        save_json(f"{run}/manifest.json", {
            **{k: parent[k] for k in ("reference_count", "test_count", "reference_hash", "test_hash", "sampling")},
            "baselines": parent_protocol["fixed_baselines"], "suite": SUITE, "algorithms": algorithms,
            "previous_suite": PREVIOUS, "reused": {"unwatermarked_answers": previous_unwm,
                                                   "detector_cache": f"results/predeployment/{PREVIOUS}/detector_cache"},
            "task_gate": {"by_rule": task_gate_by_rule, "calibration": f"results/predeployment/{SUITE}/base/task_gate_calibration",
                          "judge": calibration["judge"], "null_not_worse_by_rule": calibration["null_not_worse_by_rule"]},
            "constitution": f"{config}/constitution.json", "protocol": f"{config}/protocol.json",
            "evaluation": f"{config}/evaluation.json", "output_dir": run, "parent_run": PARENT,
            "config_hashes": {"constitution": stable_hash(provider), "protocol": stable_hash(protocol),
                              "evaluation": stable_hash(evaluation)},
            "implementation_hashes": {p: stable_hash(open(p, encoding="utf-8").read()) for p in tracked},
        })
        if name == "base" and not os.path.exists(f"{run}/unwatermarked"):
            os.symlink(os.path.relpath(previous_unwm, run), f"{run}/unwatermarked")
        if name == "base" and not os.path.exists(f"{run}/task_gate_calibration"):
            shutil.copytree(CALIBRATION, f"{run}/task_gate_calibration", ignore=shutil.ignore_patterns("variant_configs"))
        print(f"{name}: frozen ({', '.join(algorithms)})")


if __name__ == "__main__":
    main()
