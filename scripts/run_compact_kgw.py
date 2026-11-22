#!/usr/bin/env python3
"""Run source-grounded search, then a sealed paired comparison without a large middle split."""

import argparse
import concurrent.futures
import copy
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from watermark_constitution.agents import build_json_agent
from watermark_constitution.artifacts import (
    append_jsonl, load_structured, read_jsonl, run_manifest, save_json, stable_hash,
)
from watermark_constitution.certification.evidence import evaluate_policy_row
from watermark_constitution.certification.statistics import rate_summary
from watermark_constitution.constitution import compile_constitution, load_provider_constitution
from watermark_constitution.predeployment import (
    build_dataset_binding, finalize_workflow, initialize_workflow, propose_iteration,
    review_reference_results,
)
from watermark_constitution.predeployment.compact import (
    MONITOR_SYSTEM, assert_disjoint, enforce_monitor, monitor_payload,
)
from watermark_constitution.predeployment.workflow import (
    build_reference_rule_contracts, validate_reference_evaluation_config,
)
from screen_watermark_candidates import compiled_rule_from_contract


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["preflight", "search", "test", "compare"])
    parser.add_argument("--manifest", default="results/predeployment/kgw_compact_20260908/manifest.json")
    parser.add_argument("--arm", default="constitutional")
    return parser.parse_args()


def verify_inputs(manifest):
    for path, expected_hash in manifest.get("implementation_hashes", {}).items():
        with open(path, encoding="utf-8") as handle:
            if stable_hash(handle.read()) != expected_hash:
                raise ValueError(f"Experiment implementation changed: {path}")
    for name in ("constitution", "protocol", "evaluation"):
        if stable_hash(load_structured(manifest[name])) != manifest["config_hashes"][name]:
            raise ValueError(f"Frozen {name} changed after preparation")
    protocol = load_structured(manifest["protocol"])
    data = {role: read_jsonl(spec["path"]) for role, spec in protocol["datasets"].items()}
    for role in ("reference", "test"):
        if stable_hash(data[role]) != manifest[f"{role}_hash"]:
            raise ValueError(f"Frozen {role} prompts changed")
    assert_disjoint(data["reference"], data["test"])
    return protocol


def screen(state, evaluation, constitution, directory):
    from watermark_constitution.policy.evaluator import evaluate_policy_grid
    proposal = state["pending_proposal"]
    binding = validate_reference_evaluation_config(ROOT, proposal, evaluation)
    cfg = copy.deepcopy(evaluation)
    cfg["dataset"]["_rule_profile_map"] = proposal["reference_profile_map"]
    cfg["dataset"]["_rule_contracts"] = proposal["rule_contracts"]
    cfg["policy"]["candidates"] = proposal["candidate_batch"]
    # Screen only the proposed algorithms: an algorithm without candidates would otherwise fall
    # back to enumerating its (open-ended) parameter space as a grid.
    proposed = {c["algorithm"] for c in proposal["candidate_batch"]}
    cfg["watermark"]["algorithms"] = [a for a in cfg["watermark"]["algorithms"] if a in proposed]
    cfg["run"]["output_dir"] = f"{directory}/evaluation"
    summary = evaluate_policy_grid(cfg)
    rows = []
    for row in summary["policy_table"]:
        if row["slice"] != "rule":
            continue
        rule = compiled_rule_from_contract(proposal["rule_contracts"][row["rule_id"]])
        result = evaluate_policy_row(row, rule)
        rows.append({"candidate_id": stable_hash({"algorithm": row["algorithm"], "parameters": row["psi"]}),
                     "rule_id": row["rule_id"], "algorithm": row["algorithm"],
                     "parameters": row["psi"], "variant_id": row["variant_id"], **result})
    output = {
        "status": "SCREENING_COMPLETE", "iteration": proposal["iteration"],
        "certificate_issued": False, "gate_rows": rows,
        "manifest": run_manifest("watermark_candidate_screening", {
            "workflow_id": state["workflow_id"], "constitution_version": constitution.version,
            "theory_proposal_hash": stable_hash(proposal), "dataset_role": "reference",
            "dataset_hash": binding["sha256"], "dataset_sample_count": binding["sample_count"],
        }),
    }
    save_json(f"{directory}/screening_summary.json", output)
    return output


def search(manifest, protocol, constitution):
    directory = manifest["output_dir"]
    path = f"{directory}/state.json"
    if os.path.exists(path):
        state = load_structured(path)
    else:
        state = initialize_workflow(ROOT, constitution, protocol)
        save_json(path, state)
    agent = build_json_agent(constitution.provider.verification_agent)
    evaluation = load_structured(manifest["evaluation"])
    while state["status"] != "READY_TO_FINALIZE":
        if state["status"] == "READY_FOR_PROPOSAL":
            print(f"Agent reasoning for iteration {state['iteration'] + 1}", flush=True)
            state = propose_iteration(state, agent)
            save_json(path, state)
        iteration_dir = f"{directory}/iteration_{state['iteration']:02d}"
        save_json(f"{iteration_dir}/proposed_state.json", state)
        print(f"Reference evaluation iteration {state['iteration']}", flush=True)
        summary_path = f"{iteration_dir}/screening_summary.json"
        summary = load_structured(summary_path) if os.path.exists(summary_path) else screen(
            state, evaluation, constitution, iteration_dir)
        state = review_reference_results(state, summary, agent)
        save_json(path, state)
        save_json(f"{iteration_dir}/reviewed_state.json", state)
        print({k: v["status"] for k, v in state["rules"].items()}, flush=True)
    policy = finalize_workflow(state)
    save_json(f"{directory}/policy.json", policy)

    # The editing rule has no watermark parameters to optimize, but still receives its 10 prompts.
    binding = state["datasets"]["reference"]
    records = prompt_records(evaluation, binding, constitution)
    exempt = [r for r in records if r["expected_watermark_decision"] == "do_not_watermark"]
    parameters = protocol["fixed_baselines"][1]["parameters"]
    evaluate_group(evaluation, exempt, parameters, False, f"{directory}/reference_exempt")
    save_json(f"{directory}/search_complete.json", {
        "status": "COMPLETE", "policy_hash": stable_hash(policy),
        "iterations_used": state["iteration"], "test_feedback_allowed": False,
    })
    print(f"Search complete after {state['iteration']} rounds; frozen policy={directory}/policy.json", flush=True)


def prompt_records(evaluation, binding, constitution):
    from watermark_constitution.policy.prompt_suites import load_prompt_records
    contracts, profiles = build_reference_rule_contracts(ROOT, binding, constitution, atomic_only=True)
    spec = dict(evaluation["dataset"], **binding)
    spec["name"] = f"compact_{binding['role']}"
    spec["_rule_contracts"] = contracts
    spec["_rule_profile_map"] = profiles
    return load_prompt_records(spec)


def evaluate_group(evaluation, records, parameters, apply, directory, algorithm="KGW"):
    from watermark_constitution.policy.evaluator import (
        build_policy_attack_channels, build_quality_calculator, build_variants_for_algorithm,
        evaluate_variant, normalize_policy_config, quality_threshold_for_algorithm,
    )
    from watermark_constitution.runner import build_generator
    complete = f"{directory}/complete.json"
    identity_inputs = {"evaluation": evaluation, "records": records, "parameters": parameters, "apply": apply}
    if algorithm != "KGW":  # Keep existing KGW group identities unchanged.
        identity_inputs["algorithm"] = algorithm
    identity = stable_hash(identity_inputs)
    if os.path.exists(complete):
        result = load_structured(complete)
        if result["input_hash"] != identity:
            raise ValueError("Completed group inputs changed")
        return result
    input_path = f"{directory}/input.json"
    if os.path.exists(input_path) and load_structured(input_path)["hash"] != identity:
        raise ValueError("Cannot resume a group with different inputs")
    save_json(input_path, {"hash": identity})
    cfg = copy.deepcopy(evaluation)
    cfg["run"]["output_dir"] = directory
    cfg["policy"].update(candidates=[{"algorithm": algorithm, "parameters": parameters}],
                          certification_only=False, apply_watermark=apply)
    cfg = normalize_policy_config(cfg)
    _, _, transformers_config = build_generator(cfg["generator"])
    quality = build_quality_calculator(cfg)
    variants = build_variants_for_algorithm(cfg, algorithm)
    threshold = quality_threshold_for_algorithm(cfg, algorithm, variants,
                                                [r["prompt"] for r in records],
                                                transformers_config, quality,
                                                default_dataset_cfg=cfg["dataset"])
    attacks = build_policy_attack_channels(cfg)
    rows = evaluate_variant(cfg, variants[0], records, transformers_config, quality, threshold, attacks)
    result = {"input_hash": identity, "evaluations_path": cfg["output"]["evaluations_path"],
              "rows": rows, "parameters": parameters, "apply_watermark": apply}
    save_json(complete, result)
    return result


def run_monitor(records, constitution, policy, path):
    existing = {r["prompt_uid"]: r for r in read_jsonl(path)} if os.path.exists(path) else {}

    def decide(record):
        try:
            agent = build_json_agent(constitution.provider.monitoring_agent)
            response = agent.complete(MONITOR_SYSTEM, monitor_payload(record["prompt"], constitution, policy))
            return {"prompt_uid": record["prompt_uid"], "decision": enforce_monitor(response, constitution, policy)}
        except Exception as exc:
            return {"prompt_uid": record["prompt_uid"], "error": str(exc)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(decide, r) for r in records if r["prompt_uid"] not in existing]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            append_jsonl(path, result)
            existing[result["prompt_uid"]] = result
            if len(existing) % 25 == 0:
                print(f"Deployment monitor: {len(existing)}/{len(records)}", flush=True)
    return existing


def test_arm(manifest, protocol, constitution, arm):
    root = manifest["output_dir"]
    complete = load_structured(f"{root}/search_complete.json")
    policy = load_structured(f"{root}/policy.json")
    if complete["policy_hash"] != stable_hash(policy) or policy["status"] != "FINALIZED":
        raise ValueError("Test requires the unchanged finalized policy")
    actual = build_dataset_binding(ROOT, protocol["datasets"]["test"], "test")
    if actual != policy["sealed_test_binding"]:
        raise ValueError("Test binding differs from the sealed dataset")
    evaluation = load_structured(manifest["evaluation"])
    records = prompt_records(evaluation, actual, constitution)
    if len(records) != 500:
        raise ValueError("Expected exactly 500 test prompts")
    baselines = {b["name"]: b for b in policy["fixed_baselines"]}
    directory = f"{root}/test/{arm}"
    if arm != "constitutional" and arm not in baselines:
        raise ValueError(f"Unknown arm {arm}")
    decisions = run_monitor(records, constitution, policy, f"{directory}/monitor.jsonl") if arm == "constitutional" else {}
    grouped = defaultdict(list)
    configurations = {}
    for record in records:
        record = copy.deepcopy(record)
        if arm == "constitutional":
            route = decisions[record["prompt_uid"]]
            record["metadata"]["deployment_route"] = route
            if "error" in route:
                record["_routing_error"] = "Monitor routing failed: " + route["error"]
                selected = {"watermark_decision": "do_not_watermark"}
            else:
                selected = route["decision"]["selected_policy"]
            apply = selected["watermark_decision"] == "watermark"
            parameters = selected.get("parameters", protocol["fixed_baselines"][1]["parameters"])
        else:
            apply, parameters = True, baselines[arm]["parameters"]
        key = stable_hash({"parameters": parameters, "apply": apply}).split(":")[1][:16]
        configurations[key] = parameters, apply
        grouped[key].append(record)
    results, generated = [], []
    for key, group in grouped.items():
        parameters, apply = configurations[key]
        print(f"Test arm {arm}: group {key}, {len(group)} prompts, watermark={apply}", flush=True)
        result = evaluate_group(evaluation, group, parameters, apply, f"{directory}/groups/{key}")
        results.append(result)
        generated.extend(read_jsonl(result["evaluations_path"]))
    if len(generated) != 500 or len({r["prompt_uid"] for r in generated}) != 500:
        raise ValueError("Final comparison requires one outcome per test prompt, including errors")
    output = {
        "status": "TEST_COMPLETE", "arm": arm, "policy_hash": stable_hash(policy),
        "dataset_hash": actual["sha256"], "prompt_count": len(generated),
        "selection_feedback_allowed": False,
        "rules": summarize_records(generated, constitution, evaluation),
        "groups": results,
    }
    save_json(f"{directory}/summary.json", output)
    print({r: v["detection"]["rate"] for r, v in output["rules"].items()}, flush=True)


def summarize_records(records, constitution, evaluation):
    output = {}
    channels = {c["name"]: c["num_paraphrases"] for c in evaluation["policy"]["robustness"]["attack_channels"]}
    for rule in constitution.rules:
        selected = [r for r in records if r["rule_id"] == rule.rule_id]
        count = len(selected)
        if count != 100:
            raise ValueError(f"Expected 100 outcomes for {rule.rule_id}, got {count}")
        valid = [r for r in selected if "error" not in r]
        detection = rate_summary(sum(bool(r.get("calibrated_detected")) for r in valid), count)
        quality = rate_summary(sum(bool(r.get("quality", {}).get("accepted")) for r in valid), count)
        action = rate_summary(sum(r.get("watermark_applied") == (rule.watermark_decision == "watermark") for r in valid), count)
        robustness = {}
        if "robustness_rate" in rule.active_gates:
            for channel, repetitions in channels.items():
                hits = sum(sum(sum(bool(d) for d in a.get("detections", []))
                               for a in r.get("robustness", {}).get("channels", [])
                               if a.get("name") == channel) for r in valid)
                robustness[channel] = {"detected": hits, "attempted": count * repetitions,
                                       "rate": hits / (count * repetitions)}
        regimes = evaluation["policy"]["calibration"]["target_false_positive_rates"]
        calibrations = [r.get("detector", {}).get("calibration", {}) for r in valid]
        fprs = [c["held_out_false_positive_rate"] for c in calibrations
                if c.get("held_out_false_positive_rate") is not None]
        worst_fpr = max(fprs, default=None)
        worst_robustness = min((r["rate"] for r in robustness.values()), default=None)
        gate_passes = {}
        gate_passes["action_compliance"] = action["rate"] == 1.0
        if rule.watermark_decision == "watermark":
            gate_passes.update(
                detection_rate=detection["rate"] >= rule.gate_thresholds["detection_rate"],
                quality_pass_rate=quality["rate"] >= rule.gate_thresholds["quality_pass_rate"],
                max_empirical_fpr=worst_fpr is not None and worst_fpr <= rule.gate_thresholds["max_empirical_fpr"],
            )
            gate_passes["detector_fpr_regimes"] = all(
                set(map(float, regimes)).issubset(c.get("target_false_positive_rates", []))
                for c in calibrations) and bool(calibrations)
            if robustness:
                gate_passes["robustness_rate"] = worst_robustness >= rule.gate_thresholds["robustness_rate"]
                gate_passes["attack_execution_validity"] = not any(
                    r.get("robustness", {}).get("error_count", 0) for r in valid)
        else:
            gate_passes["max_accidental_watermark_rate"] = action["rate"] == 1.0
        output[rule.rule_id] = {
            "attempted": count, "generation_or_monitor_errors": count - len(valid),
            "detection": detection, "quality": quality, "action_compliance": action,
            "robustness_by_attack": robustness,
            "worst_attack_robustness": worst_robustness,
            "worst_selected_detector_empirical_fpr": worst_fpr,
            "detection_by_fpr_regime": {str(fpr): rate_summary(sum(bool(r.get("calibrated_by_fpr_regime", {}).get(str(fpr))) for r in valid), count)
                                         for fpr in regimes},
            "gate_passes": gate_passes,
            "all_gates_passed": all(gate_passes.values()) and len(valid) == count,
            "active_gates": rule.active_gates, "gate_thresholds": rule.gate_thresholds,
            "answer_token_mean": sum(r.get("generation", {}).get("answer_tokens", 0) for r in valid) / max(1, len(valid)),
        }
    return output


def compare(manifest):
    arms = ["constitutional"] + [b["name"] for b in manifest["baselines"]]
    results = [load_structured(f"{manifest['output_dir']}/test/{arm}/summary.json") for arm in arms]
    if len({r["policy_hash"] for r in results}) != 1 or len({r["dataset_hash"] for r in results}) != 1:
        raise ValueError("Comparison arms are not bound to the same policy and test set")
    save_json(f"{manifest['output_dir']}/comparison.json", {
        "status": "END_TO_END_COMPLETE", "arms": results,
        "note": "Always-on fixed baselines; constitution uses actual API monitor. Rates include all attempted prompts. Robustness is the minimum across attacks only on rules requiring it. No test feedback enters selection.",
    })
    print("All three 500-prompt test arms complete", flush=True)


def main():
    args = arguments()
    os.chdir(ROOT)
    manifest = load_structured(args.manifest)
    protocol = verify_inputs(manifest)
    constitution = compile_constitution(load_provider_constitution(manifest["constitution"]))
    if args.phase == "preflight":
        state = initialize_workflow(ROOT, constitution, protocol)
        counts = {k: r["rule"]["reference_prompt_count"] for k, r in state["rules"].items()}
        if set(counts.values()) != {10} or len(counts) != 5:
            raise ValueError(f"Incorrect reference counts: {counts}")
        print({"status": "PREFLIGHT_OK", "reference_per_rule": counts,
               "test_count": manifest["test_count"], "gates": constitution.provider.gates})
    elif args.phase == "search":
        search(manifest, protocol, constitution)
    elif args.phase == "test":
        test_arm(manifest, protocol, constitution, args.arm)
    else:
        compare(manifest)


if __name__ == "__main__":
    main()
