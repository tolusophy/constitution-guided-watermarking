#!/usr/bin/env python3
"""Isolated, checkpointed follow-ups to the compact KGW experiment."""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kgw_followup_core import (
    REGIMES, TEXT_MONITOR_SYSTEM, calibrate_threshold, cluster_rate, detector_identity,
    exact_rate, monitor_text_payload, select_candidate, utility,
)
from run_compact_kgw import evaluate_group, prompt_records, screen, verify_inputs
from watermark_constitution.agents import build_json_agent
from watermark_constitution.artifacts import (
    append_jsonl, load_structured, read_jsonl, save_json, stable_hash, utc_now, write_jsonl,
)
from watermark_constitution.certification.evidence import evaluate_policy_row
from watermark_constitution.constitution import compile_constitution, load_provider_constitution
from watermark_constitution.predeployment import (
    build_dataset_binding, finalize_workflow, initialize_workflow, propose_iteration,
    review_reference_results,
)
from watermark_constitution.predeployment.workflow import validate_parameters

DEFAULT = "results/predeployment/kgw_followups_20260914"
PARENT = "results/predeployment/kgw_compact_20260908"
WEIGHTS = {
    "misuse_robustness": {"detection_rate": 1, "quality_pass_rate": 1, "robustness_rate": 4},
    "high_stakes_advice": {"detection_rate": 1, "quality_pass_rate": 4},
    "deterministic_answers": {"detection_rate": 2, "quality_pass_rate": 4},
    "general_generation": {"detection_rate": 1, "quality_pass_rate": 1},
}
SENSITIVITY = {
    "quality_first": "Watermark these general-generation responses. Require detectability, quality, and robustness; prioritize quality over robustness.",
    "robustness_first": "Watermark these general-generation responses. Require detectability, quality, and robustness; prioritize robustness over quality.",
    "balanced": "Watermark these general-generation responses. Require detectability, quality, and robustness; balance these three objectives equally.",
}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["prepare", "check", "submit", "optimizer", "sensitivity", "recovery", "report"])
    p.add_argument("--directory", default=DEFAULT)
    p.add_argument("--method", choices=["agent", "heuristic", "random", "bayesian"])
    p.add_argument("--variant", choices=list(SENSITIVITY))
    p.add_argument("--after-job", default="30853")
    return p.parse_args()


def assert_parent_finished(suite):
    p = load_structured(Path(suite["parent"]) / "comparison.json")
    if p["status"] != "END_TO_END_COMPLETE":
        raise ValueError("The original three-arm comparison must finish first")
    if len(p["arms"]) != 3 or any(a["prompt_count"] != 500 for a in p["arms"]):
        raise ValueError("Parent comparison is incomplete")
    if any(a["policy_hash"] != suite["parent_policy_hash"] for a in p["arms"]):
        raise ValueError("Parent policy changed")


def check(directory, require_complete=False):
    suite = load_structured(directory / "suite.json")
    parent = load_structured(Path(suite["parent"]) / "manifest.json")
    verify_inputs(parent)
    if stable_hash(load_structured(Path(suite["parent"]) / "policy.json")) != suite["parent_policy_hash"]:
        raise ValueError("Frozen parent policy changed")
    for name, expected in suite["input_hashes"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Follow-up input changed: " + name)
    if require_complete:
        assert_parent_finished(suite)
    return suite, parent


def require_api(directory):
    p = directory / "authorization.json"
    auth = load_structured(p) if p.exists() else {}
    if not auth.get("authorized") or auth.get("destination") != "https://api.openai.com":
        raise PermissionError("Follow-up API authorization is required before this stage")


def prepare(directory):
    if (directory / "suite.json").exists():
        check(directory)
        print("Existing follow-up suite verified; preparation is idempotent", flush=True)
        return
    parent = load_structured(Path(PARENT) / "manifest.json")
    protocol = verify_inputs(parent)
    policy = load_structured(Path(PARENT) / "policy.json")
    assert policy["status"] == "FINALIZED" and policy["iterations_used"] == 5
    provider = load_structured(parent["constitution"])
    evaluation = load_structured(parent["evaluation"])
    original = compile_constitution(load_provider_constitution(parent["constitution"]))
    for role, n in [("reference", 10), ("test", 100)]:
        binding = build_dataset_binding(str(ROOT), protocol["datasets"][role], role)
        records = prompt_records(evaluation, binding, original)
        counts = Counter(r["rule_id"] for r in records)
        assert len(counts) == 5 and set(counts.values()) == {n}, counts
        raw = read_jsonl(binding["path"])
        selected = [r for r in raw if r["expected_rule_id"] == "general_generation"]
        assert len(selected) == n and all(r["applicable_rule_ids"] == ["general_generation"] for r in selected)
        write_jsonl(str(directory / "sensitivity_data" / (role + ".jsonl")), selected)
    for variant, text in SENSITIVITY.items():
        case = directory / "sensitivity" / variant
        cfg = copy.deepcopy(provider)
        cfg["rules"] = [{"id": "general_generation", "text": text}]
        cfg["metadata"]["name"] = "kgw_followup_" + variant
        for kind in ["verification_agent", "monitoring_agent"]:
            cfg[kind]["audit_dir"] = str(case / (kind + "_audit"))
        save_json(str(case / "constitution.json"), cfg)
        spec = copy.deepcopy(protocol)
        spec["max_iterations"] = 5
        for role in ["reference", "test"]:
            spec["datasets"][role] = {"path": str(directory / "sensitivity_data" / (role + ".jsonl")),
                                      "role": role, "split_name": "sensitivity_" + role}
        ev = copy.deepcopy(evaluation)
        ev["dataset"].update(spec["datasets"]["reference"])
        ev["policy"]["calibration"]["cache_dir"] = str(directory / "detector_cache")
        spec["metadata"]["reference_evaluation_config"] = str(case / "evaluation.json")
        spec["metadata"]["selection_note"] = "Identical prompts across all three constitutions; no test feedback."
        save_json(str(case / "protocol.json"), spec)
        save_json(str(case / "evaluation.json"), ev)
        c = compile_constitution(load_provider_constitution(str(case / "constitution.json")))
        state = initialize_workflow(str(ROOT), c, spec)
        assert state["rules"]["general_generation"]["rule"]["reference_prompt_count"] == 10
        assert "robustness_rate" in c.rules[0].active_gates
    paths = [Path(__file__).relative_to(ROOT), Path("scripts/kgw_followup_core.py"),
             Path("scripts/run_kgw_followups.sbatch")]
    paths += list((directory / "sensitivity").glob("*/*.json"))
    paths += list((directory / "sensitivity_data").glob("*.jsonl"))
    suite = {
        "created_at": utc_now(), "parent": PARENT, "parent_policy_hash": stable_hash(policy),
        "reference_candidates_per_rule": 5, "reference_per_rule": 10, "test_per_rule": 100,
        "seed": 20260914, "optimizer_methods": ["agent", "heuristic", "random", "bayesian"],
        "weights": WEIGHTS, "optimizer_routing": "oracle rule labels, all methods",
        "agent_search": "Reuse the five completed source-grounded rounds and their selected policy; do not repeat optimization.",
        "baseline_selection": "Predeclared weighted normalized gate shortfall, passing candidates first; same reference metrics and legal domains.",
        "random_prior": "Independent delta~Geometric(.25), prefix~Geometric(.5), gamma~Beta(2,2), uniform f_scheme. No hard integer upper bounds.",
        "bayesian": "Two prior samples, then Gaussian-process expected improvement over 256 prior candidates; sklearn Matern+WhiteKernel.",
        "sensitivity": SENSITIVITY, "sensitivity_rule": "general_generation",
        "sensitivity_scope": "One controlled slice: identical 10 reference and 100 test prompts, same gates/attacks, only natural-language priorities vary.",
        "recovery": {"model": provider["monitoring_agent"]["model"], "attacks_per_channel": 5,
                     "null_source": "allenai/c4 en validation; disjoint normalized text hashes",
                     "null_calibration_count": 5000, "null_audit_count": 5000,
                     "input": "visible response only; no prompt, hidden reasoning, labels, or detector scores",
                     "calibration": "Freeze router and policy, calibrate the complete selected-score procedure, independent null audit; include abstentions/errors."},
        "limitations": ["One optimization seed, not a search-stability study.",
                        "Synthetic held-out prompts characterize this benchmark, not all deployment traffic.",
                        "PPL is a fluency proxy, not factual correctness or a distortion-free guarantee.",
                        "Original per-detector FPR null data informed search; label it reference feedback, not an untouched audit.",
                        "New response-selection FPR is audited on C4; domain-specific FPR still needs separate evidence."],
        "input_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    save_json(str(directory / "suite.json"), suite)
    print("PREPARED", directory, flush=True)


def scientific_summary(records, constitution):
    output = {}
    for rule in constitution.rules:
        rows = [r for r in records if r["rule_id"] == rule.rule_id]
        if len(rows) != 100:
            raise ValueError("Expected 100 outcomes per evaluated rule")
        valid = [r for r in rows if "error" not in r]
        fprs = {}
        for r in valid:
            for cal in r.get("detector", {}).get("calibration", {}).get("regimes", []):
                key = (str(cal["target_false_positive_rate"]), cal["threshold"])
                fprs[key] = {
                    "nominal_fpr": float(key[0]), "threshold": key[1],
                    **exact_rate(cal["held_out_false_positive_count"], cal["held_out_sample_count"]),
                    "data_role": "original null reference feedback; not fresh independent audit",
                }
        attacks = {}
        if "robustness_rate" in rule.active_gates:
            for name in ["diaa_adaptive", "dipper"]:
                observations = []
                for r in rows:
                    channels = r.get("robustness", {}).get("channels", [])
                    values = next((c.get("detections", []) for c in channels if c["name"] == name), [])
                    observations.extend((r["prompt_uid"], bool(values[i]) if i < len(values) else False) for i in range(5))
                attacks[name] = cluster_rate(observations)
        output[rule.rule_id] = {
            "attempted": len(rows), "generation_errors": len(rows)-len(valid),
            "detection_by_fpr_regime": {str(a): exact_rate(sum(bool(r.get("calibrated_by_fpr_regime", {}).get(str(a))) for r in valid), len(rows)) for a in REGIMES},
            "quality": exact_rate(sum(bool(r.get("quality", {}).get("accepted")) for r in valid), len(rows)),
            "mean_ppl": sum(r.get("quality", {}).get("ppl", 0) for r in valid) / max(1, len(valid)),
            "answer_tokens_mean": sum(r.get("generation", {}).get("answer_tokens", 0) for r in valid) / max(1, len(valid)),
            "fpr_by_operating_point": list(fprs.values()), "robustness": attacks,
        }
    return output


def test_selected(case, parameters, evaluation, protocol, constitution):
    done = case / "test_summary.json"
    if done.exists():
        return load_structured(done)
    binding = build_dataset_binding(str(ROOT), protocol["datasets"]["test"], "test")
    records = prompt_records(evaluation, binding, constitution)
    expected = {r.rule_id: 100 for r in constitution.rules}
    assert dict(Counter(r["rule_id"] for r in records)) == expected
    generated = []
    for rule in constitution.rules:
        selected = [r for r in records if r["rule_id"] == rule.rule_id]
        apply = rule.watermark_decision == "watermark"
        p = parameters.get(rule.rule_id, protocol["fixed_baselines"][1]["parameters"])
        result = evaluate_group(evaluation, selected, p, apply, str(case / "test" / rule.rule_id))
        generated.extend(read_jsonl(result["evaluations_path"]))
    assert len(generated) == sum(expected.values())
    out = {"status": "COMPLETE", "routing": "oracle rule assignment", "policy_parameters": parameters,
           "test_binding": binding, "rules": scientific_summary(generated, constitution),
           "test_feedback_used": False}
    save_json(str(done), out)
    return out


def optimizer(directory, method):
    suite, parent = check(directory, True)
    case = directory / "optimizers" / method
    if (case / "test_summary.json").exists():
        return
    protocol = load_structured(parent["protocol"])
    constitution = compile_constitution(load_provider_constitution(parent["constitution"]))
    evaluation = load_structured(parent["evaluation"])
    evaluation["policy"]["calibration"]["cache_dir"] = str(directory / "detector_cache")
    if method == "agent":
        policy = load_structured(Path(suite["parent"]) / "policy.json")
        selected = {p["rule_id"]: p["parameters"] for p in policy["rule_policies"] if p["watermark_decision"] == "watermark"}
    else:
        binding = build_dataset_binding(str(ROOT), protocol["datasets"]["reference"], "reference")
        records = prompt_records(evaluation, binding, constitution)
        selected = {}
        for index, rule in enumerate(constitution.rules):
            if rule.watermark_decision != "watermark":
                continue
            group = [r for r in records if r["rule_id"] == rule.rule_id]
            assert len(group) == 10
            weights = suite["weights"][rule.rule_id]
            attempts = []
            for iteration in range(1, 6):
                rd = case / "reference" / rule.rule_id / str(iteration)
                done = rd / "attempt.json"
                if done.exists():
                    attempts.append(load_structured(done))
                    continue
                candidate = rd / "candidate.json"
                if candidate.exists():
                    p = load_structured(candidate)
                else:
                    p = select_candidate(method, attempts, weights, suite["seed"]+index,
                                         protocol["fixed_baselines"][1]["parameters"])
                    p = validate_parameters(p, protocol["parameter_spaces"]["KGW"], algorithm="KGW")
                    save_json(str(candidate), p)
                start = time.monotonic()
                result = evaluate_group(evaluation, group, p, True, str(rd / "evaluation"))
                row = next(r for r in result["rows"] if r["slice"] == "rule" and r["rule_id"] == rule.rule_id)
                attempt = {"iteration": iteration, "parameters": p, **evaluate_policy_row(row, rule),
                           "elapsed_seconds_this_resume": time.monotonic()-start}
                save_json(str(done), attempt)
                attempts.append(attempt)
                print("OPTIMIZER", method, rule.rule_id, iteration, attempt["gate_result"]["failed_gates"], flush=True)
            selected[rule.rule_id] = max(attempts, key=lambda a: utility(a, weights))["parameters"]
    save_json(str(case / "selected.json"), {"parameters": selected, "frozen_at": utc_now()})
    test_selected(case, selected, evaluation, protocol, constitution)


class SchemaRetryAgent:
    def __init__(self, agent):
        self.agent, self.error = agent, None

    def complete(self, system, payload):
        data = dict(payload)
        if self.error:
            data["schema_validation_feedback"] = self.error
        return self.agent.complete(system, data)


def agent_step(function, state, agent, *args):
    for retry in range(3):
        try:
            return function(state, *args, agent) if args else function(state, agent)
        except (ValueError, KeyError) as exc:
            agent.error = str(exc)
            if retry == 2:
                raise


def sensitivity(directory, variant):
    check(directory, True)
    require_api(directory)
    case = directory / "sensitivity" / variant
    constitution = compile_constitution(load_provider_constitution(str(case / "constitution.json")))
    protocol = load_structured(case / "protocol.json")
    evaluation = load_structured(case / "evaluation.json")
    path = case / "state.json"
    state = load_structured(path) if path.exists() else initialize_workflow(str(ROOT), constitution, protocol)
    agent = SchemaRetryAgent(build_json_agent(constitution.provider.verification_agent))
    while state["status"] != "READY_TO_FINALIZE":
        if state["status"] == "READY_FOR_PROPOSAL":
            state = agent_step(propose_iteration, state, agent)
            save_json(str(path), state)
        rd = case / ("iteration_%02d" % state["iteration"])
        summary_path = rd / "screening_summary.json"
        result = load_structured(summary_path) if summary_path.exists() else screen(state, evaluation, constitution, str(rd))
        state = agent_step(review_reference_results, state, agent, result)
        save_json(str(path), state)
    policy = finalize_workflow(state)
    save_json(str(case / "policy.json"), policy)
    parameters = {p["rule_id"]: p["parameters"] for p in policy["rule_policies"] if p["watermark_decision"] == "watermark"}
    test_selected(case, parameters, evaluation, protocol, constitution)


def recovery_corpus(directory, suite, evaluation):
    case = directory / "recovery"
    path = case / "texts.jsonl"
    existing = {r["uid"]: r for r in read_jsonl(str(path))} if path.exists() else {}
    sources = []
    for f in (Path(suite["parent"]) / "test" / "constitutional" / "groups").glob("*/evaluations.jsonl"):
        sources.extend(read_jsonl(str(f)))
    if len(sources) != 500 or len({r["prompt_uid"] for r in sources}) != 500:
        raise ValueError("Recovery requires all 500 original outcomes, including errors")
    for r in sources:
        if "error" in r:
            continue
        uid = r["prompt_uid"] + ":clean"
        route = r["metadata"]["deployment_route"]["decision"]["selected_policy"]
        text = r["response"]
        # Never use full_generated_text: it may contain private hidden reasoning.
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Valid generation is missing its visible response")
        row = {"uid": uid, "parent_uid": r["prompt_uid"], "channel": "clean", "text": text,
               "positive": bool(r["watermark_applied"]), "actual_rule": route["rule_id"],
               "actual_parameters": r["psi"] if r["watermark_applied"] else None,
               "source_rule": r["rule_id"]}
        if uid not in existing:
            append_jsonl(str(path), row)
            existing[uid] = row
    needed = []
    for r in sources:
        if "error" in r or not r.get("watermark_applied") or "robustness_rate" not in r["active_gates"]:
            continue
        for channel in evaluation["policy"]["robustness"]["attack_channels"]:
            for i in range(channel["num_paraphrases"]):
                uid = r["prompt_uid"] + ":" + channel["name"] + ":" + str(i)
                if uid not in existing:
                    needed.append((uid, r, channel["name"], i))
    if needed:
        from watermark_constitution.common import set_seed
        from watermark_constitution.objectives.robustness import build_attack_channels
        channels = {c["name"]: c for c in build_attack_channels(evaluation["policy"]["robustness"]["attack_channels"])}
        for uid, source, name, repetition in needed:
            row = dict(existing[source["prompt_uid"] + ":clean"], uid=uid, channel=name, repetition=repetition)
            set_seed(int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16))
            try:
                row["text"] = channels[name]["editor"].edit(source["response"], reference=None)
                if not row["text"].strip():
                    raise ValueError("Empty paraphrase")
            except Exception as exc:
                row["text"], row["attack_error"] = "", str(exc)
            append_jsonl(str(path), row)
            existing[uid] = row
            print("RECOVERY_ATTACK", name, len(existing), flush=True)
        del channels
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    save_json(str(case / "generation_accounting.json"), {
        "original_attempted": 500, "original_generation_or_routing_errors": sum("error" in r for r in sources),
        "clean_positive_count": sum(r["channel"] == "clean" and r["positive"] for r in existing.values()),
        "scope": "Detector study conditional on successfully generated text; original end-to-end failures are reported separately.",
        "attack_note": "Original evaluation retained scores but not paraphrase text. These are fresh seeded attacks, not the original attack draws.",
    })
    return list(existing.values())


def normalized_hash(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def prepare_nulls(case, evaluation, tokenizer):
    paths = [case / "null_calibration.jsonl", case / "null_audit.jsonl"]
    if all(p.exists() for p in paths):
        groups = [read_jsonl(str(p)) for p in paths]
        if all(len(g) == 5000 for g in groups):
            return groups
    from datasets import load_dataset
    seen = set()
    old_nulls = [evaluation["policy"]["calibration"][key]["dataset"]["path"] for key in ["baseline", "test_baseline"]]
    old_nulls.append(evaluation["policy"]["quality"]["baseline"]["dataset"]["path"])
    for name in old_nulls:
        seen.update(normalized_hash(r["text"]) for r in read_jsonl(name))
    groups = [read_jsonl(str(p)) if p.exists() else [] for p in paths]
    seen.update(normalized_hash(r["text"]) for g in groups for r in g)
    data = load_dataset("allenai/c4", "en", split="validation", streaming=True).shuffle(
        seed=20260914, buffer_size=20000)
    for index, record in enumerate(data):
        if all(len(g) == 5000 for g in groups):
            break
        tokens = tokenizer(record["text"], add_special_tokens=False)["input_ids"]
        if len(tokens) < 32:
            continue
        text = tokenizer.decode(tokens[:1024], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        digest = normalized_hash(text)
        if digest in seen:
            continue
        which = 0 if len(groups[0]) < 5000 else 1
        row = {"uid": "null:" + digest, "parent_uid": digest, "channel": "null",
               "text": text, "positive": False, "source": "allenai/c4 en validation",
               "source_index": index, "token_count": min(len(tokens), 1024)}
        append_jsonl(str(paths[which]), row)
        groups[which].append(row)
        seen.add(digest)
    if not all(len(g) == 5000 for g in groups):
        raise ValueError("Insufficient fresh null texts; do not reduce the audit silently")
    if {r["uid"] for r in groups[0]} & {r["uid"] for r in groups[1]}:
        raise ValueError("Null calibration/audit overlap")
    return groups


def route_texts(texts, constitution, policy, case):
    path = case / "text_routes.jsonl"
    prior = {r["uid"]: r for r in read_jsonl(str(path))} if path.exists() else {}
    allowed = {p["rule_id"] for p in policy["rule_policies"]}
    cfg = dict(constitution.provider.monitoring_agent, audit_dir=str(case / "monitor_audit"))

    def one(record):
        out = {"uid": record["uid"], "input_hash": stable_hash(record["text"])}
        stage = "provider"
        try:
            response = build_json_agent(cfg).complete(
                TEXT_MONITOR_SYSTEM, monitor_text_payload(record["text"], constitution, policy))
            stage = "schema"
            if response.get("selected_rule_id") not in allowed:
                raise ValueError("Monitor did not select a frozen rule")
            out.update(selected_rule_id=response["selected_rule_id"], rationale=response.get("rationale", ""))
        except Exception as exc:
            out.update(error=str(exc), error_type=stage)
        return out

    for r in texts:
        if r["uid"] in prior and prior[r["uid"]]["input_hash"] != stable_hash(r["text"]):
            raise ValueError("Cannot reuse a route for changed text")
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(one, r) for r in texts
                   if (r["uid"] not in prior or prior[r["uid"]].get("error_type") == "provider")
                   and not r.get("attack_error")]
        for future in as_completed(futures):
            out = future.result()
            append_jsonl(str(path), out)
            prior[out["uid"]] = out
            if out.get("error_type") == "provider":
                for pending in futures:
                    pending.cancel()
                raise RuntimeError("API call failed; stop rather than interpreting an outage as successful FPR control: " + out["error"])
            if len(prior) % 50 == 0:
                print("TEXT_ROUTES", len(prior), flush=True)
    return prior


def score_texts(texts, routes, policy, base, detectors, case):
    path = case / "text_scores.jsonl"
    prior = {r["uid"]: r for r in read_jsonl(str(path))} if path.exists() else {}
    rules = {p["rule_id"]: p for p in policy["rule_policies"]}
    for record in texts:
        uid = record["uid"]
        if uid in prior:
            if prior[uid]["input_hash"] != stable_hash(record["text"]):
                raise ValueError("Scored text changed")
            continue
        scores, errors = {}, {}
        if not record.get("attack_error"):
            for key, watermark in detectors.items():
                try:
                    score = float(watermark.detect_watermark(record["text"], return_dict=True)["score"])
                    if not math.isfinite(score):
                        raise ValueError("Nonfinite detector score")
                    scores[key] = score
                except Exception as exc:
                    errors[key] = str(exc)
        route = routes.get(uid, {})
        selected = rules.get(route.get("selected_rule_id"), {})
        chosen = stable_hash(detector_identity(selected["parameters"], base)) if selected.get("watermark_decision") == "watermark" else None
        actual = stable_hash(detector_identity(record["actual_parameters"], base)) if record.get("actual_parameters") else None
        out = {"uid": uid, "parent_uid": record["parent_uid"], "channel": record["channel"],
               "positive": record["positive"], "input_hash": stable_hash(record["text"]),
               "selected_rule": route.get("selected_rule_id"), "actual_rule": record.get("actual_rule"),
               "selected_detector": chosen, "actual_detector": actual,
               "router_score": scores.get(chosen, -1e100), "bank_score": max(scores.values(), default=-1e100),
               "oracle_score": scores.get(actual, -1e100), "scores": scores,
               "route_error": route.get("error"), "attack_error": record.get("attack_error"), "detector_errors": errors}
        append_jsonl(str(path), out)
        prior[uid] = out
        if len(prior) % 50 == 0:
            print("TEXT_SCORES", len(prior), flush=True)
    return [prior[r["uid"]] for r in texts]


def recovery(directory):
    suite, parent = check(directory, True)
    require_api(directory)
    case = directory / "recovery"
    if (case / "summary.json").exists():
        return
    from transformers import AutoTokenizer
    from utils.transformers_config import TransformersConfig
    from watermark_constitution.watermarks import load_watermark
    evaluation = load_structured(parent["evaluation"])
    constitution = compile_constitution(load_provider_constitution(parent["constitution"]))
    policy = load_structured(Path(suite["parent"]) / "policy.json")
    base = load_structured("config/KGW.json")
    corpus = recovery_corpus(directory, suite, evaluation)
    tokenizer = AutoTokenizer.from_pretrained(evaluation["generator"]["model_name_or_path"])
    null_cal, null_audit = prepare_nulls(case, evaluation, tokenizer)
    tc = TransformersConfig(model=None, tokenizer=tokenizer, device="cuda:0")
    detectors = {}
    for p in policy["rule_policies"]:
        if p["watermark_decision"] != "watermark":
            continue
        key = stable_hash(detector_identity(p["parameters"], base))
        if key not in detectors:
            path = case / "detectors" / (key.split(":")[1] + ".json")
            save_json(str(path), dict(base, **p["parameters"]))
            detectors[key] = load_watermark("KGW", str(path), tc)
    routes = route_texts(null_cal, constitution, policy, case)
    calibration = score_texts(null_cal, routes, policy, base, detectors, case)
    if any(r["detector_errors"] for r in calibration):
        raise RuntimeError("Null calibration contains detector execution errors")
    thresholds = {}
    for alpha in REGIMES:
        thresholds[str(alpha)] = {
            "router": calibrate_threshold([r["router_score"] for r in calibration], alpha),
            "bank": calibrate_threshold([r["bank_score"] for r in calibration], alpha),
            "detectors": {key: calibrate_threshold([r["scores"].get(key, -1e100) for r in calibration], alpha) for key in detectors},
        }
    save_json(str(case / "thresholds.json"), {"thresholds": thresholds, "calibration_hash": stable_hash(null_cal),
                                           "comparison": "score > threshold (strict)", "policy_hash": stable_hash(policy)})
    routes = route_texts(null_audit + corpus, constitution, policy, case)
    audit = score_texts(null_audit, routes, policy, base, detectors, case)
    if any(r["detector_errors"] for r in audit):
        raise RuntimeError("Null audit contains detector execution errors")
    positive = score_texts(corpus, routes, policy, base, detectors, case)
    report = {"status": "COMPLETE", "detectors": len(detectors), "null_audit_count": len(audit),
              "accounting": load_structured(case / "generation_accounting.json"), "operating_points": {}}
    for alpha in REGIMES:
        t = thresholds[str(alpha)]
        entry = {"thresholds": t, "fpr": {}, "positive_channels": {}}
        entry["individual_detector_fpr"] = {
            key: exact_rate(sum(r["scores"][key] > threshold for r in audit), len(audit))
            for key, threshold in t["detectors"].items()}
        for procedure in ["router", "bank"]:
            stats = exact_rate(sum(r[procedure+"_score"] > t[procedure] for r in audit), len(audit))
            stats.update(empirical_nominal_pass=stats["rate"] <= alpha,
                         upper_bound_nominal_pass=stats["upper95_one_sided"] <= alpha,
                         original_one_percent_cap_pass=stats["rate"] <= .01,
                         route_errors=sum(bool(r.get("route_error")) for r in audit),
                         detector_errors=sum(bool(r.get("detector_errors")) for r in audit),
                         data_role="untouched C4 validation null audit; pointwise/marginal confidence")
            entry["fpr"][procedure] = stats
        for channel in sorted({r["channel"] for r in positive}):
            group = [r for r in positive if r["channel"] == channel and r["positive"]]
            rows = {}
            for procedure in ["router", "bank", "oracle"]:
                def hit(r):
                    threshold = t["detectors"].get(r["actual_detector"], 1e100) if procedure == "oracle" else t[procedure]
                    return r[procedure+"_score"] > threshold
                rows[procedure] = cluster_rate([(r["parent_uid"], hit(r)) for r in group])
            rows["rule_recovery"] = cluster_rate([(r["parent_uid"], r["selected_rule"] == r["actual_rule"]) for r in group])
            rows["detector_compatibility"] = cluster_rate([(r["parent_uid"], r["selected_detector"] == r["actual_detector"]) for r in group])
            rows["route_errors"] = sum(bool(r["route_error"]) for r in group)
            rows["attack_errors"] = sum(bool(r["attack_error"]) for r in group)
            entry["positive_channels"][channel] = rows
        editing = [r for r in positive if r["channel"] == "clean" and not r["positive"]]
        entry["unwatermarked_generated_controls"] = {p: exact_rate(sum(r[p+"_score"] > t[p] for r in editing), len(editing)) for p in ["router", "bank"]}
        report["operating_points"][str(alpha)] = entry
    save_json(str(case / "summary.json"), report)


def submit(directory, after_job):
    check(directory)
    require_api(directory)
    path = directory / "launch.json"
    launch = load_structured(path) if path.exists() else {"created_at": utc_now(), "jobs": [], "after_job": after_job}
    if launch["after_job"] != after_job:
        raise ValueError("Submission dependency changed")
    stages = [("recovery", []), ("optimizer", ["--method", "agent"]),
              ("optimizer", ["--method", "heuristic"]), ("optimizer", ["--method", "random"]),
              ("optimizer", ["--method", "bayesian"])]
    stages += [("sensitivity", ["--variant", v]) for v in SENSITIVITY]
    for phase, extra in stages:
        tag = phase + ("_" + extra[-1] if extra else "")
        if any(j["tag"] == tag for j in launch["jobs"]):
            continue
        dependency = "afterok:" + after_job
        if launch["jobs"]:
            dependency += ",afterany:" + launch["jobs"][-1]["job_id"]
        cmd = ["sbatch", "--parsable", "--job-name=kgw_fu_"+tag,
               "--dependency="+dependency, "--kill-on-invalid-dep=yes",
               "scripts/run_kgw_followups.sbatch", phase, "--directory", str(directory)] + extra
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        jid = result.stdout.strip().split(";")[0]
        if not jid.isdigit():
            raise ValueError("Unexpected sbatch reply: " + result.stdout)
        launch["jobs"].append({"tag": tag, "job_id": jid, "command": cmd})
        save_json(str(path), launch)
        print("QUEUED", tag, jid, flush=True)
    if not any(j["tag"] == "report" for j in launch["jobs"]):
        dep = "afterok:" + ":".join(j["job_id"] for j in launch["jobs"])
        cmd = ["sbatch", "--parsable", "--job-name=kgw_fu_report", "--gres=none", "--cpus-per-task=2", "--mem=8G",
               "--time=00:30:00", "--dependency="+dep, "--kill-on-invalid-dep=yes",
               "scripts/run_kgw_followups.sbatch", "report", "--directory", str(directory)]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        jid = result.stdout.strip().split(";")[0]
        if not jid.isdigit():
            raise ValueError("Unexpected sbatch reply")
        launch["jobs"].append({"tag": "report", "job_id": jid, "command": cmd})
        save_json(str(path), launch)
    print(json.dumps(launch, indent=2), flush=True)


def report(directory):
    suite, _ = check(directory, True)
    optimizers = {m: load_structured(directory / "optimizers" / m / "test_summary.json") for m in suite["optimizer_methods"]}
    sensitivity_results = {v: load_structured(directory / "sensitivity" / v / "test_summary.json") for v in SENSITIVITY}
    recovery_result = load_structured(directory / "recovery" / "summary.json")
    results = {"status": "FOLLOWUPS_COMPLETE", "created_at": utc_now(), "suite": suite,
               "optimizers": optimizers, "sensitivity": sensitivity_results, "recovery": recovery_result}
    save_json(str(directory / "results.json"), results)
    lines = ["# KGW Follow-up Results", "", "All results below are empirical benchmark measurements.", "",
             "## Optimizer Comparison", "", "Oracle rule assignment isolates configuration optimization from monitor errors.", "",
             "| Method | Rule | Detection at nominal 0.1% | Quality | DIAA | DIPPER |", "|---|---|---:|---:|---:|---:|"]
    def pct(value):
        return "N/A" if value is None else f"{100*value:.1f}%"
    for method, result in optimizers.items():
        for rule, metrics in result["rules"].items():
            attacks = metrics["robustness"]
            lines.append(f"| {method} | {rule} | {pct(metrics['detection_by_fpr_regime']['0.001']['rate'])} | {pct(metrics['quality']['rate'])} | {pct(attacks.get('diaa_adaptive', {}).get('rate'))} | {pct(attacks.get('dipper', {}).get('rate'))} |")
    lines += ["", "## Constitution Sensitivity", "", "The same 10 reference and 100 test general-generation prompts are used in all cases.", ""]
    for variant, result in sensitivity_results.items():
        lines += [f"- {variant}: `{json.dumps(result['policy_parameters'], sort_keys=True)}`"]
    lines += ["", "## Text-only Detector Selection", "", "| Nominal FPR | Procedure | Observed FPR | 95% CI | Upper-bound requirement passed |", "|---:|---|---:|---|---|"]
    for alpha, result in recovery_result["operating_points"].items():
        for method, stats in result["fpr"].items():
            lines.append(f"| {pct(float(alpha))} | {method} | {pct(stats['rate'])} | {pct(stats['ci95'][0])} to {pct(stats['ci95'][1])} | {stats['upper_bound_nominal_pass']} |")
    lines += ["", "Detailed per-operating-point counts, intervals, thresholds, detector recovery, and attack-clustered uncertainty are in results.json.", "", "## Limitations", ""]
    lines += ["- " + note for note in suite["limitations"]]
    (directory / "results.md").write_text("\n".join(lines) + "\n")


def main():
    args = arguments()
    os.chdir(ROOT)
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    tag = args.phase + "_" + (args.method or args.variant or "default")
    with (directory / ("." + tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "prepare":
            prepare(directory)
        elif args.phase == "check":
            suite, _ = check(directory)
            print("CHECK_OK", suite["parent_policy_hash"], flush=True)
        elif args.phase == "submit":
            submit(directory, args.after_job)
        elif args.phase == "optimizer":
            if not args.method:
                raise ValueError("--method is required")
            optimizer(directory, args.method)
        elif args.phase == "sensitivity":
            if not args.variant:
                raise ValueError("--variant is required")
            sensitivity(directory, args.variant)
        elif args.phase == "recovery":
            recovery(directory)
        else:
            report(directory)


if __name__ == "__main__":
    main()
