#!/usr/bin/env python3
"""Freeze C-KGW v2: the web-research verification agent with every post-submission fix.

Main run (kgw_compact_20260908) prompts, seed, gates, legal domains, iteration budget, and
evaluation, plus:
  agent       gpt-5.6-sol, xhigh reasoning, bounded web research (arXiv, PMLR, OpenReview,
              ACL Anthology, GitHub), with the KGW code, repetition-aware config, and the
              full KGW paper source in its source bundle
  detection   ignore_repeated_ngrams (config/KGW_repetition_aware.json), fresh calibration
  quality     judged task_accuracy gate (gpt-5.4-mini, >= 0.5) besides the perplexity gate
  hardware    single-card evaluation (generation models parked on CPU during attacks)
  monitor     gpt-5.4-nano, high reasoning
Optimizer baselines (random, Bayesian) reuse this run's protocol, evaluation, and gates.
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from watermark_constitution.artifacts import load_structured, read_jsonl, save_json, stable_hash
from watermark_constitution.constitution import compile_constitution, load_provider_constitution

RUN_NAME = "kgw_ckgw_v2_20261022"
PARENT = "kgw_compact_20260908"
RUN = f"results/predeployment/{RUN_NAME}"
CONFIG = f"config/experiments/{RUN_NAME}"
BASE = "config/KGW_repetition_aware.json"
PAPER = "watermark/kgw/papers/arxiv_2301_10226/main.tex"


def main():
    os.chdir(ROOT)
    if os.path.exists(f"{RUN}/manifest.json"):
        raise SystemExit("Run already frozen; do not overwrite")
    os.makedirs(RUN, exist_ok=True)
    os.makedirs(CONFIG, exist_ok=True)
    parent = load_structured(f"results/predeployment/{PARENT}/manifest.json")
    gate = load_structured("config/experiments/task_quality_gate.json")

    provider = load_structured(f"config/experiments/{PARENT}/constitution.json")
    provider["metadata"]["name"] = RUN_NAME
    provider["gates"].update(gate["provider_gates"])
    agent = provider["verification_agent"]
    agent.update(model="gpt-5.6-sol", reasoning_effort="xhigh", max_new_tokens=65536,
                 audit_dir=f"{RUN}/verification_audit")
    agent["research"] = {
        "enabled": True, "cache_dir": f"{RUN}/research", "max_tool_calls": 10, "max_output_tokens": 32768,
        "allowed_domains": ["arxiv.org", "proceedings.mlr.press", "openreview.net", "aclanthology.org", "github.com"],
    }
    provider["monitoring_agent"].update(model="gpt-5.4-nano", reasoning_effort="high", audit_dir=f"{RUN}/monitor_audit")
    save_json(f"{CONFIG}/constitution.json", provider)
    compiled = compile_constitution(load_provider_constitution(f"{CONFIG}/constitution.json"))
    assert all("task_accuracy" in r.active_gates for r in compiled.rules if r.watermark_decision == "watermark")

    protocol = load_structured(f"config/experiments/{PARENT}/protocol.json")
    for spec in protocol["algorithms"]:
        spec["config_paths"] = [BASE]
        spec["paper_paths"] = [PAPER]
    protocol["metadata"] = {**protocol.get("metadata", {}), "parent_run": PARENT,
                            "reference_evaluation_config": f"{CONFIG}/evaluation.json",
                            "selection_note": "C-KGW v2. Only the 50 reference prompts can influence selection.",
                            "research_context": "Bounded web research with cached citations, plus the KGW paper source and code.",
                            "fixed_fields": {k: v for k, v in load_structured(BASE).items()
                                             if k not in protocol["parameter_spaces"]["KGW"]}}
    for role in ("reference", "test"):
        rows = read_jsonl(protocol["datasets"][role]["path"])
        assert stable_hash(rows) == parent[f"{role}_hash"], role

    evaluation = load_structured(f"config/experiments/{PARENT}/evaluation.json")
    evaluation["run"].update(name=RUN_NAME, output_dir=f"{RUN}/evaluation")
    evaluation["watermark"]["config_paths"]["KGW"] = BASE
    evaluation["policy"]["calibration"]["cache_dir"] = f"{RUN}/detector_cache"
    evaluation["policy"]["robustness"].update(enabled=True, single_card=True)
    task = copy.deepcopy(gate["policy_task_quality"])
    task["unwatermarked_answers"] = [
        "results/predeployment/kgw_unwatermarked_20261016/reference/unwatermarked/evaluations.jsonl",
        "results/predeployment/kgw_unwatermarked_20261016/test/unwatermarked/evaluations.jsonl",
    ]
    evaluation["policy"]["task_quality"] = task
    save_json(f"{CONFIG}/protocol.json", protocol)
    save_json(f"{CONFIG}/evaluation.json", evaluation)

    tracked = ["config/KGW.json", BASE, PAPER, "watermark/kgw/kgw.py", "watermark_constitution/agents.py",
               "watermark_constitution/research.py", "watermark_constitution/predeployment/source.py",
               "watermark_constitution/predeployment/workflow.py", "watermark_constitution/predeployment/compact.py",
               "watermark_constitution/policy/evaluator.py", "watermark_constitution/policy/serving.py",
               "watermark_constitution/objectives/task_quality.py", "watermark_constitution/constitution/compiler.py",
               "scripts/run_compact_kgw.py"]
    save_json(f"{RUN}/manifest.json", {
        **{k: parent[k] for k in ("reference_count", "test_count", "reference_hash", "test_hash",
                                  "baselines", "baseline_watermark_policy", "sampling")},
        "constitution": f"{CONFIG}/constitution.json", "protocol": f"{CONFIG}/protocol.json",
        "evaluation": f"{CONFIG}/evaluation.json", "output_dir": RUN, "parent_run": PARENT,
        "config_hashes": {"constitution": stable_hash(provider), "protocol": stable_hash(protocol),
                          "evaluation": stable_hash(evaluation)},
        "implementation_hashes": {p: stable_hash(open(p, encoding="utf-8").read()) for p in tracked},
    })
    print(f"Prepared {RUN_NAME}")


if __name__ == "__main__":
    main()
