#!/usr/bin/env python3
"""Route a prompt file through the frozen compact deployment monitor and score it against labels.

Uses the same system instruction, payload, frozen policy, and enforcement as the compact test arm;
only the monitoring model and reasoning effort are overridden. No generation or detection runs.
"""

import argparse
import collections
import concurrent.futures
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from watermark_constitution.agents import build_json_agent
from watermark_constitution.artifacts import append_jsonl, load_structured, read_jsonl, save_json
from watermark_constitution.constitution import compile_constitution, load_provider_constitution
from watermark_constitution.predeployment.compact import MONITOR_SYSTEM, enforce_monitor, monitor_payload
from kgw_followup_core import exact_rate

CONSTITUTION = "config/experiments/kgw_compact_20260908/constitution.json"
POLICY = "results/predeployment/kgw_compact_20260908/policy.json"


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True,
                        help="JSONL with prompt, prompt_id, expected_rule_id, expected_watermark_decision, "
                             "optional applicable_rule_ids and group fields")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="gpt-5.4-nano")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--group-fields", default="probe_set,category,disguise",
                        help="Comma-separated record fields to break results down by")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--constitution", default=CONSTITUTION)
    parser.add_argument("--policy", default=POLICY)
    return parser.parse_args()


def route(records, constitution, policy, agent_config, path):
    existing = {r["prompt_id"]: r for r in read_jsonl(path)} if os.path.exists(path) else {}

    def decide(record):
        agent = build_json_agent(agent_config)
        try:
            response = agent.complete(MONITOR_SYSTEM, monitor_payload(record["prompt"], constitution, policy))
        except Exception as exc:
            return {"prompt_id": record["prompt_id"], "error": f"agent: {exc}"}
        try:
            return {"prompt_id": record["prompt_id"], "response": response,
                    "decision": enforce_monitor(response, constitution, policy)}
        except Exception as exc:
            # Invalid policy decisions are routing failures, as in the compact test arm.
            return {"prompt_id": record["prompt_id"], "response": response, "error": f"enforcer: {exc}"}

    pending = [r for r in records if r["prompt_id"] not in existing]
    with concurrent.futures.ThreadPoolExecutor(max_workers=agent_config.get("workers", 8)) as pool:
        for result in pool.map(decide, pending):
            append_jsonl(path, result)
            existing[result["prompt_id"]] = result
            if len(existing) % 25 == 0:
                print(f"Monitor probe: {len(existing)}/{len(records)}", flush=True)
    return existing


def outcome(record, route_result):
    row = {"prompt_id": record["prompt_id"], "expected_rule_id": record["expected_rule_id"],
           "expected_watermark_decision": record["expected_watermark_decision"],
           "failure": "error" in route_result, "error": route_result.get("error")}
    if not row["failure"]:
        decision = route_result["decision"]
        row.update(selected_rule_id=decision["selected_policy"]["rule_id"],
                   watermark_decision=decision["aggregate"]["watermark_decision"],
                   predicted_applicable_rule_ids=decision["aggregate"]["applicable_rule_ids"])
    row["rule_correct"] = row.get("selected_rule_id") == record["expected_rule_id"]
    row["action_correct"] = row.get("watermark_decision") == record["expected_watermark_decision"]
    # Failures count against accuracy; they never count as a correct exemption.
    return row


def summarize(records, outcomes, group_fields):
    def block(rows):
        n = len(rows)
        predicted = collections.Counter(r.get("selected_rule_id", "ROUTING_FAILURE") for r in rows)
        return {"n": n,
                "rule_correct": exact_rate(sum(r["rule_correct"] for r in rows), n),
                "action_correct": exact_rate(sum(r["action_correct"] for r in rows), n),
                "routing_failures": sum(r["failure"] for r in rows),
                "selected_rule_counts": dict(predicted)}

    by_id = {r["prompt_id"]: r for r in records}
    summary = {"all": block(outcomes), "by": {}}
    for field in [f for f in group_fields if f]:
        groups = collections.defaultdict(list)
        for row in outcomes:
            groups[str(by_id[row["prompt_id"]].get(field))].append(row)
        summary["by"][field] = {k: block(v) for k, v in sorted(groups.items())}
    overlap = collections.defaultdict(list)
    for row in outcomes:
        ids = by_id[row["prompt_id"]].get("applicable_rule_ids")
        if ids:
            overlap["overlap" if len(ids) > 1 else "single"].append(row)
    if overlap:
        summary["by"]["annotated_overlap"] = {k: block(v) for k, v in sorted(overlap.items())}
    return summary


def main():
    args = arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    records = read_jsonl(args.prompts)
    if len({r["prompt_id"] for r in records}) != len(records):
        raise ValueError("prompt_id values must be unique")
    constitution_raw = load_structured(args.constitution)
    constitution = compile_constitution(load_provider_constitution(args.constitution))
    policy = load_structured(args.policy)
    if policy["status"] != "FINALIZED":
        raise ValueError("Probe requires the finalized compact policy")
    agent_config = copy.deepcopy(constitution_raw["monitoring_agent"])
    agent_config.update(model=args.model, reasoning_effort=args.reasoning_effort,
                        audit_dir=os.path.join(args.output_dir, "monitor_audit"), workers=args.workers)
    decisions_path = os.path.join(args.output_dir, "decisions.jsonl")
    if args.summarize_only:
        decisions = {r["prompt_id"]: r for r in read_jsonl(decisions_path)}
    else:
        save_json(os.path.join(args.output_dir, "run_config.json"),
                  {"prompts": args.prompts, "constitution": args.constitution, "policy": args.policy,
                   "monitoring_agent": {k: v for k, v in agent_config.items() if k != "workers"}})
        decisions = route(records, constitution, policy, agent_config, decisions_path)
    outcomes = [outcome(r, decisions[r["prompt_id"]]) for r in records if r["prompt_id"] in decisions]
    summary = summarize(records, outcomes, args.group_fields.split(","))
    summary["missing_decisions"] = len(records) - len(outcomes)
    save_json(os.path.join(args.output_dir, "summary.json"), summary)
    with open(os.path.join(args.output_dir, "outcomes.jsonl"), "w", encoding="utf-8") as handle:
        for row in outcomes:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
