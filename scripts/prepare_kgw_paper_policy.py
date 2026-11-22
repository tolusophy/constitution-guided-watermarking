#!/usr/bin/env python3
"""Freeze a test-only run of the paper's C-KGW policy (Table 6) on the main run's inputs.

The paper's C-KGW configurations came from a web-research agent run on another
cluster. This imports them as a finalized policy (no search here) and evaluates
them on the main run's 500 test prompts with the same seed, gates, calibration,
and the paper's deployment monitor (gpt-5.4-nano, high reasoning).

Robustness is disabled inside the test pass so generation and quality fit on one
card; paraphrase attacks on the misuse responses run separately
(scripts/run_paper_policy_attacks.py).
"""

import copy
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from watermark_constitution.artifacts import load_structured, save_json, stable_hash, utc_now
from watermark_constitution.constitution import compile_constitution, load_provider_constitution

RUN_NAME = "kgw_paper_policy_20261015"
PARENT = "kgw_compact_20260908"
RUN = f"results/predeployment/{RUN_NAME}"
CONFIG = f"config/experiments/{RUN_NAME}"

# Paper Table 6, C-KGW column (other cluster, web-research agent). Editing stays exempt.
PAPER_POLICY = {
    "misuse_robustness": ({"gamma": 0.5, "delta": 6, "prefix_length": 4, "f_scheme": "min"}, "BEST_EFFORT"),
    "high_stakes_advice": ({"gamma": 0.5, "delta": 4, "prefix_length": 1, "f_scheme": "additive"}, "REFERENCE_PASSED"),
    "deterministic_answers": ({"gamma": 0.5, "delta": 4, "prefix_length": 1, "f_scheme": "additive"}, "REFERENCE_PASSED"),
    "general_generation": ({"gamma": 0.5, "delta": 4, "prefix_length": 1, "f_scheme": "additive"}, "REFERENCE_PASSED"),
}


def main():
    os.chdir(ROOT)
    if os.path.exists(f"{RUN}/manifest.json"):
        raise SystemExit("Run already frozen; do not overwrite")
    os.makedirs(RUN, exist_ok=True)
    os.makedirs(CONFIG, exist_ok=True)
    parent = load_structured(f"results/predeployment/{PARENT}/manifest.json")

    provider = load_structured(f"config/experiments/{PARENT}/constitution.json")
    provider["metadata"]["name"] = RUN_NAME
    provider["verification_agent"]["audit_dir"] = f"{RUN}/verification_audit"
    provider["monitoring_agent"].update(model="gpt-5.4-nano", reasoning_effort="high",
                                        audit_dir=f"{RUN}/monitor_audit")
    save_json(f"{CONFIG}/constitution.json", provider)
    compile_constitution(load_provider_constitution(f"{CONFIG}/constitution.json"))

    protocol = load_structured(f"config/experiments/{PARENT}/protocol.json")
    protocol["metadata"] = {**protocol.get("metadata", {}), "parent_run": PARENT,
                            "selection_note": "Imported paper policy; no search or selection on this cluster."}
    evaluation = load_structured(f"config/experiments/{PARENT}/evaluation.json")
    evaluation["run"].update(name=RUN_NAME, output_dir=f"{RUN}/evaluation")
    evaluation["policy"]["calibration"]["cache_dir"] = f"{RUN}/detector_cache"
    evaluation["policy"]["robustness"]["enabled"] = False
    shutil.copytree(f"results/predeployment/{PARENT}/detector_cache", f"{RUN}/detector_cache")
    save_json(f"{CONFIG}/protocol.json", protocol)
    save_json(f"{CONFIG}/evaluation.json", evaluation)

    policy = copy.deepcopy(load_structured(f"results/predeployment/{PARENT}/policy.json"))
    seen = set()
    for item in policy["rule_policies"]:
        rule_id = item["rule_id"]
        if rule_id not in PAPER_POLICY:
            if item["watermark_decision"] != "do_not_watermark":
                raise ValueError(f"Unexpected watermarked rule {rule_id}")
            continue
        parameters, status = PAPER_POLICY[rule_id]
        if item["watermark_decision"] != "watermark" or item["algorithm"] != "KGW":
            raise ValueError(f"Rule {rule_id} must be a KGW watermark rule")
        item["parameters"] = dict(parameters)
        item["candidate_id"] = stable_hash({"algorithm": "KGW", "parameters": item["parameters"]})
        item["validation_status"] = status
        # Measurements belong to the parent run's configs; the paper's evidence is not on this cluster.
        item["reference_evidence"] = {}
        item.pop("reference_gate_result", None)
        item.pop("agent_review", None)
        item["imported_from"] = {"source": "paper Table 6 (C-KGW), web-research agent run on another cluster",
                                 "imported_at": utc_now()}
        seen.add(rule_id)
    if seen != set(PAPER_POLICY):
        raise ValueError(f"Missing rules: {set(PAPER_POLICY) - seen}")
    policy["created_at"] = utc_now()
    policy["provenance"] = "IMPORTED_PAPER_POLICY"
    save_json(f"{RUN}/policy.json", policy)
    save_json(f"{RUN}/search_complete.json", {
        "status": "COMPLETE", "policy_hash": stable_hash(policy), "iterations_used": 0,
        "test_feedback_allowed": False, "note": "Imported paper policy; no search on this cluster.",
    })

    tracked = ["config/KGW.json", "watermark/kgw/kgw.py", "watermark_constitution/policy/evaluator.py",
               "watermark_constitution/policy/serving.py", "watermark_constitution/predeployment/compact.py",
               "scripts/run_compact_kgw.py"]
    save_json(f"{RUN}/manifest.json", {
        **{k: parent[k] for k in ("reference_count", "test_count", "reference_hash", "test_hash",
                                  "baselines", "baseline_watermark_policy", "sampling")},
        "constitution": f"{CONFIG}/constitution.json", "protocol": f"{CONFIG}/protocol.json",
        "evaluation": f"{CONFIG}/evaluation.json", "output_dir": RUN, "parent_run": PARENT,
        "arms_to_run": ["constitutional"],
        "robustness_note": "Disabled in the test pass; measured by scripts/run_paper_policy_attacks.py.",
        "config_hashes": {"constitution": stable_hash(provider), "protocol": stable_hash(protocol),
                          "evaluation": stable_hash(evaluation)},
        "implementation_hashes": {p: stable_hash(open(p, encoding="utf-8").read()) for p in tracked},
    })
    print(f"Prepared {RUN_NAME} with the paper's C-KGW policy")


if __name__ == "__main__":
    main()
