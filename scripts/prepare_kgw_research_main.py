#!/usr/bin/env python3
"""Freeze a web-research agent run on the main run's (kgw_compact_20260908) inputs.

Same 50 reference / 500 test prompts, gates, legal domains, iteration budget,
generation seed, and evaluation as the main run, so the agent's test results are
directly comparable with the existing Fixed A/B and random-search rows. Only the
verification agent changes (bounded web research on) and the deployment monitor
is gpt-5.4-nano with high reasoning, as in the paper's main results.
"""

import copy
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from watermark_constitution.artifacts import load_structured, read_jsonl, save_json, stable_hash
from watermark_constitution.constitution import compile_constitution, load_provider_constitution

RUN_NAME = "kgw_web_research_main_20261013"
PARENT = "kgw_compact_20260908"
RUN = f"results/predeployment/{RUN_NAME}"
CONFIG = f"config/experiments/{RUN_NAME}"


def main():
    os.chdir(ROOT)
    if os.path.exists(f"{RUN}/manifest.json"):
        raise SystemExit("Protocol already frozen; do not overwrite an existing run")
    os.makedirs(RUN, exist_ok=True)
    os.makedirs(CONFIG, exist_ok=True)
    parent = load_structured(f"results/predeployment/{PARENT}/manifest.json")

    provider = load_structured(f"config/experiments/{PARENT}/constitution.json")
    provider["metadata"]["name"] = RUN_NAME
    provider["verification_agent"]["audit_dir"] = f"{RUN}/verification_audit"
    provider["verification_agent"]["research"] = load_structured(
        "config/experiments/verification_agent.web_research.json")["research"]
    provider["verification_agent"]["research"]["cache_dir"] = f"{RUN}/research"
    provider["monitoring_agent"].update(model="gpt-5.4-nano", reasoning_effort="high",
                                        audit_dir=f"{RUN}/monitor_audit")
    save_json(f"{CONFIG}/constitution.json", provider)
    compile_constitution(load_provider_constitution(f"{CONFIG}/constitution.json"))

    # Prompts are read in place from the parent run; hashes must match its manifest.
    protocol = load_structured(f"config/experiments/{PARENT}/protocol.json")
    reference = read_jsonl(protocol["datasets"]["reference"]["path"])
    test = read_jsonl(protocol["datasets"]["test"]["path"])
    assert stable_hash(reference) == parent["reference_hash"], "Reference prompts differ from main run"
    assert stable_hash(test) == parent["test_hash"], "Test prompts differ from main run"
    protocol["metadata"] = {
        **protocol.get("metadata", {}),
        "reference_evaluation_config": f"{CONFIG}/evaluation.json",
        "selection_note": "Web-research agent on the main run's inputs. Only the 50 reference prompts can influence selection.",
        "research_context": "Bounded web research with cached citations; no local paper context.",
        "monitoring_agent": "gpt-5.4-nano with high reasoning effort.",
        "parent_run": PARENT,
    }

    evaluation = load_structured(f"config/experiments/{PARENT}/evaluation.json")
    evaluation["run"].update(name=RUN_NAME, output_dir=f"{RUN}/evaluation")
    evaluation["policy"]["calibration"]["cache_dir"] = f"{RUN}/detector_cache"
    # Same nulls and configs give identical thresholds; reuse the parent's calibrations.
    shutil.copytree(f"results/predeployment/{PARENT}/detector_cache", f"{RUN}/detector_cache")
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
        **{k: parent[k] for k in ("reference_count", "test_count", "reference_hash", "test_hash",
                                  "baselines", "baseline_watermark_policy", "sampling")},
        "constitution": f"{CONFIG}/constitution.json",
        "protocol": f"{CONFIG}/protocol.json",
        "evaluation": f"{CONFIG}/evaluation.json",
        "output_dir": RUN,
        "parent_run": PARENT,
        "arms_to_run": ["constitutional"],
        "baseline_note": "Fixed A/B and random search are reused from the main run and kgw_followups_20260914 on identical prompts.",
        "config_hashes": {"constitution": stable_hash(provider), "protocol": stable_hash(protocol),
                          "evaluation": stable_hash(evaluation)},
        "implementation_hashes": {path: stable_hash(open(path, encoding="utf-8").read()) for path in tracked},
    })
    print(f"Prepared {RUN_NAME}: {len(reference)} reference / {len(test)} test prompts (main-run inputs)")


if __name__ == "__main__":
    main()
