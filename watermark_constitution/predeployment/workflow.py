"""Source-grounded, reference-only watermark predeployment workflow."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional

from watermark_constitution.artifacts import stable_hash, utc_now
from watermark_constitution.certification.evidence import (
    invalidate_attack_errors,
    invalidate_generation_errors,
)
from watermark_constitution.certification.statistics import evaluate_statistical_gates
from watermark_constitution.constitution.aggregation import (
    aggregate_rule_requirements,
    profile_id,
)
from watermark_constitution.constitution.schema import CompiledConstitution
from watermark_constitution.predeployment.source import (
    build_source_bundle,
    source_bundle_for_agent,
    validate_source_citations,
)


SCHEMA_VERSION = "source_grounded_predeployment/v1"
PROPOSAL_SYSTEM_PROMPT = """You are the provider's watermark verification agent.
Reason directly from the supplied watermark implementation and configuration files. Do not
assume a manually curated theory summary. Analyze how every legal hyperparameter changes
generation and detection, distinguish code-backed facts from empirical hypotheses, and select
exactly one best configuration for each unresolved natural-language constitution rule. Compare
all provider-selected watermark algorithms when more than one is supplied. For each rule,
gate_priority must be a permutation of required_gate_priority_members: include every listed gate
exactly once and order them by the rule's natural-language priorities. For an overlap profile,
respect its recurrence-derived objective_priority while keeping every hard gate mandatory. Cite
the exact source lines supporting each mechanistic claim. You may change only parameters listed
in legal_parameter_domains. Serving-model generation settings, datasets, attacks, detector
calibration, and provider gates are immutable in this optimization loop. On iterations after the
first, every rule proposal must be a legal configuration that has not already been measured for
that rule; do not repeat an incumbent while proposing an out-of-scope system change. Return only
JSON matching the requested schema.
"""
REVIEW_SYSTEM_PROMPT = """You are the provider's watermark verification agent reviewing
reference-set measurements. Use the natural-language constitution, the actual watermark source,
and all measured attempts. For every unresolved rule, select the strongest measured incumbent
according to that rule's priorities, explain each failed gate and the next change to try, and cite
the source lines that make the proposed revision plausible. Never invent measurements, weaken a
provider gate, or choose an unevaluated configuration. Next-iteration guidance may change only
the watermark parameters in legal_parameter_domains; serving generation settings, datasets,
attacks, detector calibration, and gates are fixed. Return only JSON.
All active gates are mandatory even when the rule prioritizes quality. If no attempt passes,
explicitly weigh measured gate shortfalls; do not treat a small PPL improvement as satisfaction
of a failed detectability gate. PPL alone is not evidence of distributional distortion-freeness.
"""


def initialize_workflow(
    repository_root: str,
    constitution: CompiledConstitution,
    protocol: Dict[str, Any],
) -> Dict[str, Any]:
    """Bind source, legal domains, datasets, and baselines before optimization starts."""
    root = os.path.realpath(repository_root)
    algorithm_entries = list(protocol.get("algorithms") or [])
    source_bundle = build_source_bundle(root, algorithm_entries)
    selected = set(constitution.provider.watermarks)
    bundled = {entry["name"] for entry in source_bundle["algorithms"]}
    if selected != bundled:
        raise ValueError(
            "Protocol source algorithms must exactly match the provider selection: "
            f"selected={sorted(selected)}, bundled={sorted(bundled)}"
        )

    spaces = copy.deepcopy(protocol.get("parameter_spaces") or {})
    if set(spaces) != selected:
        raise ValueError("A legal parameter domain is required for every selected algorithm")
    for name, schema in spaces.items():
        validate_parameters({}, schema, require_all=False, algorithm=name)
        if protocol.get("restrict_parameters_to_config", False):
            entry = next(item for item in algorithm_entries if item["name"] == name)
            config_keys = set()
            for path in entry.get("config_paths", []):
                with open(os.path.join(root, path), encoding="utf-8") as handle:
                    config_keys.update(json.load(handle))
            if set(schema) - config_keys:
                raise ValueError(f"{name} tunables must be fields of its selected config")

    datasets = protocol.get("datasets") or {}
    reference = build_dataset_binding(root, datasets.get("reference") or {}, "reference")
    test = build_dataset_binding(root, datasets.get("test") or {}, "test")
    if reference["sha256"] == test["sha256"]:
        raise ValueError("Reference and test datasets must be distinct")

    baselines = []
    for item in protocol.get("fixed_baselines") or []:
        algorithm = str(item.get("algorithm") or "")
        if algorithm not in selected:
            raise ValueError(f"Fixed baseline uses an unselected algorithm: {algorithm}")
        parameters = validate_parameters(
            item.get("parameters") or {}, spaces[algorithm], algorithm=algorithm
        )
        baselines.append(
            {
                "name": str(item.get("name") or "").strip(),
                "algorithm": algorithm,
                "parameters": parameters,
            }
        )
    if any(not item["name"] for item in baselines):
        raise ValueError("Every fixed baseline requires a name")
    if len({item["name"] for item in baselines}) != len(baselines):
        raise ValueError("Fixed baseline names must be unique")

    max_iterations = int(protocol.get("max_iterations", 8))
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    rule_contracts, reference_profile_map = build_reference_rule_contracts(
        root, reference, constitution,
        atomic_only=protocol.get("rule_scope") == "atomic",
    )
    rule_states = {}
    for rule_id, contract in rule_contracts.items():
        no_watermark = contract["watermark_decision"] == "do_not_watermark"
        rule_states[rule_id] = {
            "rule": contract,
            "status": "DO_NOT_WATERMARK" if no_watermark else "PENDING",
            "attempts": [],
            "incumbent_candidate_id": None,
            "incumbent_review": None,
            "validated_iteration": None,
        }

    identity = {
        "constitution_version": constitution.version,
        "source_bundle_hash": source_bundle["bundle_hash"],
        "reference_hash": reference["sha256"],
        "test_hash": test["sha256"],
        "max_iterations": max_iterations,
        "rule_contracts_hash": stable_hash(rule_contracts),
        "reference_profile_map_hash": stable_hash(reference_profile_map),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "workflow_id": stable_hash(identity),
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "status": "READY_FOR_PROPOSAL",
        "iteration": 0,
        "max_iterations": max_iterations,
        "constitution": constitution.to_dict(),
        "source_bundle": source_bundle,
        "parameter_spaces": spaces,
        "datasets": {"reference": reference, "test": test},
        "fixed_baselines": baselines,
        "rules": rule_states,
        "reference_profile_map": reference_profile_map,
        "pending_proposal": None,
        "history": [],
        "metadata": copy.deepcopy(protocol.get("metadata") or {}),
    }


MAX_REPAIR_REQUESTS = 2


def _complete_with_repair(agent, system: str, payload: Dict[str, Any], validate):
    """Algorithm 1 VALIDATEORREQUESTREPAIR: return the rejection to the agent and re-request.

    Deterministic validation is unchanged; only a malformed or illegal response is
    re-requested, with the exact rejection, at most MAX_REPAIR_REQUESTS times.
    """
    repairs = []
    raw = agent.complete(system, payload)
    while True:
        try:
            return validate(raw), repairs
        except (ValueError, TypeError) as error:
            if len(repairs) >= MAX_REPAIR_REQUESTS:
                raise
            repairs.append(str(error))
            raw = agent.complete(system, {**payload, "repair_request": {
                "rejected_reason": str(error),
                "instruction": "Your previous response was rejected by deterministic validation. Return a "
                               "complete corrected response that satisfies required_response_schema exactly, "
                               "changing only what is needed to resolve the rejection.",
            }})


def propose_iteration(state: Dict[str, Any], agent) -> Dict[str, Any]:
    """Ask the verification agent for one source-grounded config per unresolved rule."""
    _require_state(state, "READY_FOR_PROPOSAL")
    unresolved = _rule_ids_with_status(state, "PENDING")
    if not unresolved:
        raise ValueError("No unresolved watermarked rules remain")
    iteration = int(state["iteration"]) + 1
    if iteration > int(state["max_iterations"]):
        raise ValueError("The predeployment iteration budget is exhausted")

    payload = {
        "task": "Select one configuration for every unresolved rule.",
        "iteration": iteration,
        "maximum_iterations": state["max_iterations"],
        "provider_constitution": state["constitution"]["provider"],
        "unresolved_rules": [
            {
                **state["rules"][rule_id]["rule"],
                "required_gate_priority_members": [
                    name
                    for name in state["rules"][rule_id]["rule"]["active_gates"]
                    if name != "detector_fpr_regimes"
                ],
                "required_tradeoff_members": [
                    name
                    for name in state["rules"][rule_id]["rule"]["active_gates"]
                    if name != "detector_fpr_regimes"
                ],
            }
            for rule_id in unresolved
        ],
        "legal_parameter_domains": state["parameter_spaces"],
        "immutable_experiment_settings": [
            "serving-model generation settings",
            "reference dataset and prompt allocation",
            "attack definitions and repetitions",
            "detector calibration procedure and FPR regimes",
            "provider gates",
        ],
        "already_measured_configurations": {
            rule_id: [
                {
                    "algorithm": attempt["algorithm"],
                    "parameters": copy.deepcopy(attempt["parameters"]),
                }
                for attempt in state["rules"][rule_id]["attempts"]
            ]
            for rule_id in unresolved
        },
        "watermark_source": source_bundle_for_agent(state["source_bundle"]),
        "empirical_history": {
            rule_id: _attempts_for_agent(state["rules"][rule_id])
            for rule_id in unresolved
        },
        "required_response_schema": {
            "algorithm_analysis": [
                {
                    "algorithm": "provider-selected algorithm",
                    "mechanics": ["code-grounded observation"],
                    "parameter_effects": {"parameter": "code-backed effect or hypothesis"},
                    "detector_dependencies": ["configuration/key fields used by detection"],
                    "theoretical_claims": ["claim derivable from code or mathematics"],
                    "limitations": ["claim requiring empirical verification"],
                    "source_citations": [
                        {
                            "path": "bundled repository-relative path",
                            "start_line": 1,
                            "end_line": 1,
                            "claim": "claim supported by these lines",
                        }
                    ],
                }
            ],
            "rule_proposals": [
                {
                    "rule_id": "unresolved rule id",
                    "algorithm": "provider-selected algorithm",
                    "parameters": {"every legal parameter": "value"},
                    "gate_priority": [
                        "every required_gate_priority_members entry exactly once, in priority order"
                    ],
                    "reasoning": "rule- and source-grounded rationale",
                    "parameter_reasoning": {"every parameter": "rationale"},
                    "expected_tradeoffs": {
                        "every required_tradeoff_members entry": "expected effect and uncertainty"
                    },
                    "theoretical_assessment": {
                        "claims": ["rule-specific analytical claim"],
                        "assumptions": ["assumption required by the claim"],
                        "unknowns_requiring_reference_validation": ["empirical unknown"],
                    },
                    "source_citations": [
                        {
                            "path": "bundled repository-relative path",
                            "start_line": 1,
                            "end_line": 1,
                            "claim": "claim supported by these lines",
                        }
                    ],
                }
            ],
        },
    }
    (analyses, proposals), repairs = _complete_with_repair(
        agent, PROPOSAL_SYSTEM_PROMPT, payload,
        lambda raw: (_validate_algorithm_analyses(raw.get("algorithm_analysis"), state),
                     _validate_rule_proposals(raw.get("rule_proposals"), state, unresolved)))
    candidate_batch = _candidate_batch(proposals)
    proposal = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "REFERENCE_PROPOSAL",
        "workflow_id": state["workflow_id"],
        "constitution_version": state["constitution"]["version"],
        "source_bundle_hash": state["source_bundle"]["bundle_hash"],
        "iteration": iteration,
        "reference_binding": copy.deepcopy(state["datasets"]["reference"]),
        "unresolved_rule_ids": unresolved,
        "rule_contracts": {
            rule_id: copy.deepcopy(rule_state["rule"])
            for rule_id, rule_state in state["rules"].items()
        },
        "reference_profile_map": copy.deepcopy(state["reference_profile_map"]),
        "algorithm_analysis": analyses,
        "rule_proposals": proposals,
        "candidate_batch": candidate_batch,
    }
    if repairs:
        proposal["repair_requests"] = repairs
    proposal["proposal_hash"] = stable_hash(proposal)
    output = copy.deepcopy(state)
    output["status"] = "READY_FOR_REFERENCE_SCREENING"
    output["iteration"] = iteration
    output["pending_proposal"] = proposal
    output["updated_at"] = utc_now()
    output["history"].append(
        {
            "event": "PROPOSAL_CREATED",
            "iteration": iteration,
            "proposal_hash": proposal["proposal_hash"],
            "rule_ids": unresolved,
            "created_at": utc_now(),
        }
    )
    return output


def review_reference_results(
    state: Dict[str, Any],
    screening_summary: Dict[str, Any],
    agent,
) -> Dict[str, Any]:
    """Record reference evidence, freeze passes, and let the agent retain incumbents."""
    _require_state(state, "READY_FOR_REFERENCE_SCREENING")
    proposal = state.get("pending_proposal") or {}
    _validate_screening_binding(state, proposal, screening_summary)
    row_index = {
        (row.get("rule_id"), row.get("candidate_id")): row
        for row in screening_summary.get("gate_rows") or []
    }
    output = copy.deepcopy(state)
    failed_rule_ids = []
    for proposed in proposal["rule_proposals"]:
        rule_id = proposed["rule_id"]
        key = (rule_id, proposed["candidate_id"])
        if key not in row_index:
            raise ValueError(f"Reference screening is missing result {rule_id}/{key[1]}")
        row = copy.deepcopy(row_index[key])
        if row.get("algorithm") != proposed["algorithm"]:
            raise ValueError(f"Screening algorithm mismatch for {rule_id}")
        measured_parameters = validate_parameters(
            row.get("parameters") or {},
            state["parameter_spaces"][proposed["algorithm"]],
            algorithm=proposed["algorithm"],
        )
        if measured_parameters != proposed["parameters"]:
            raise ValueError(f"Screening parameter mismatch for {rule_id}")
        _validate_gate_result(row.get("gate_result"), output["rules"][rule_id]["rule"])
        attempt = {
            "iteration": proposal["iteration"],
            "candidate_id": proposed["candidate_id"],
            "algorithm": proposed["algorithm"],
            "parameters": proposed["parameters"],
            "proposal_reasoning": proposed["reasoning"],
            "gate_priority": proposed["gate_priority"],
            "source_citations": proposed["source_citations"],
            "evidence": row.get("evidence") or {},
            "gate_result": row["gate_result"],
        }
        rule_state = output["rules"][rule_id]
        rule_state["attempts"].append(attempt)
        if row["gate_result"]["passed"]:
            rule_state["status"] = "VALIDATED"
            rule_state["incumbent_candidate_id"] = proposed["candidate_id"]
            rule_state["incumbent_review"] = {
                "assessment": "All active provider gates passed on the bound reference set.",
                "failed_gate_analysis": {},
                "next_iteration_guidance": None,
            }
            rule_state["validated_iteration"] = proposal["iteration"]
        else:
            failed_rule_ids.append(rule_id)

    reviews = {}
    if failed_rule_ids:
        reviews = _request_incumbent_reviews(output, failed_rule_ids, agent)
        for rule_id, review in reviews.items():
            rule_state = output["rules"][rule_id]
            rule_state["incumbent_candidate_id"] = review["incumbent_candidate_id"]
            rule_state["incumbent_review"] = review

    output["pending_proposal"] = None
    output["updated_at"] = utc_now()
    remaining = _rule_ids_with_status(output, "PENDING")
    if not remaining or int(output["iteration"]) >= int(output["max_iterations"]):
        output["status"] = "READY_TO_FINALIZE"
    else:
        output["status"] = "READY_FOR_PROPOSAL"
    output["history"].append(
        {
            "event": "REFERENCE_RESULTS_REVIEWED",
            "iteration": proposal["iteration"],
            "screening_summary_hash": stable_hash(screening_summary),
            "validated_rule_ids": [
                rule_id
                for rule_id in proposal["unresolved_rule_ids"]
                if output["rules"][rule_id]["status"] == "VALIDATED"
            ],
            "unresolved_rule_ids": remaining,
            "created_at": utc_now(),
        }
    )
    return output


def amend_workflow_gates(
    repository_root: str,
    state: Dict[str, Any],
    screening_summary: Dict[str, Any],
    constitution: CompiledConstitution,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Remove provider gates and re-score stored evidence without rerunning models.

    Reuse is deliberately limited to gate removals. Adding a gate or changing a retained
    threshold may require evidence the completed screen did not collect.
    """
    _require_state(state, "READY_FOR_REFERENCE_SCREENING")
    proposal = state.get("pending_proposal") or {}
    _validate_screening_binding(state, proposal, screening_summary)

    old_provider = copy.deepcopy(state["constitution"]["provider"])
    new_constitution = constitution.to_dict()
    new_provider = copy.deepcopy(new_constitution["provider"])
    old_gates = dict(old_provider.pop("gates", {}) or {})
    new_gates = dict(new_provider.pop("gates", {}) or {})
    old_provider.pop("version", None)
    new_provider.pop("version", None)
    if old_provider != new_provider:
        raise ValueError("A gate amendment cannot change provider rules, agents, or watermarks")
    added = set(new_gates) - set(old_gates)
    changed = {
        name
        for name in set(old_gates) & set(new_gates)
        if old_gates[name] != new_gates[name]
    }
    if added or changed:
        raise ValueError(
            "Stored evidence can only be reused when gates are removed: "
            f"added={sorted(added)}, changed={sorted(changed)}"
        )
    removed = sorted(set(old_gates) - set(new_gates))
    if not removed:
        raise ValueError("The amended constitution does not remove any provider gate")

    contracts, profile_map = build_reference_rule_contracts(
        repository_root, state["datasets"]["reference"], constitution
    )
    if set(contracts) != set(state["rules"]) or profile_map != state["reference_profile_map"]:
        raise ValueError("A gate amendment cannot change rule or reference-profile coverage")

    original_state_hash = stable_hash(state)
    original_screening_hash = stable_hash(screening_summary)
    output = copy.deepcopy(state)
    output["constitution"] = new_constitution
    output["reference_profile_map"] = profile_map
    for rule_id, rule_state in output["rules"].items():
        rule_state["rule"] = copy.deepcopy(contracts[rule_id])
        active = set(contracts[rule_id]["active_gates"])
        for attempt in rule_state.get("attempts") or []:
            attempt["gate_priority"] = [
                name for name in attempt.get("gate_priority") or [] if name in active
            ]
            attempt["gate_result"] = _evaluate_stored_evidence(
                attempt.get("evidence") or {}, contracts[rule_id]
            )

    identity = {
        "constitution_version": constitution.version,
        "source_bundle_hash": output["source_bundle"]["bundle_hash"],
        "reference_hash": output["datasets"]["reference"]["sha256"],
        "test_hash": output["datasets"]["test"]["sha256"],
        "max_iterations": output["max_iterations"],
        "rule_contracts_hash": stable_hash(contracts),
        "reference_profile_map_hash": stable_hash(profile_map),
    }
    previous_workflow_id = output["workflow_id"]
    output["workflow_id"] = stable_hash(identity)

    amended_proposal = copy.deepcopy(proposal)
    amended_proposal["workflow_id"] = output["workflow_id"]
    amended_proposal["constitution_version"] = constitution.version
    amended_proposal["rule_contracts"] = copy.deepcopy(contracts)
    for item in amended_proposal.get("rule_proposals") or []:
        active = set(contracts[item["rule_id"]]["active_gates"])
        item["gate_priority"] = [
            name for name in item.get("gate_priority") or [] if name in active
        ]
        item["expected_tradeoffs"] = {
            name: value
            for name, value in (item.get("expected_tradeoffs") or {}).items()
            if name in active
        }
    amended_proposal.pop("proposal_hash", None)
    amended_proposal["proposal_hash"] = stable_hash(amended_proposal)
    output["pending_proposal"] = amended_proposal
    output["updated_at"] = utc_now()
    output["history"].append(
        {
            "event": "PROVIDER_GATES_AMENDED",
            "iteration": output["iteration"],
            "removed_gates": removed,
            "previous_workflow_id": previous_workflow_id,
            "previous_state_hash": original_state_hash,
            "previous_screening_summary_hash": original_screening_hash,
            "created_at": utc_now(),
        }
    )

    amended_screening = copy.deepcopy(screening_summary)
    for row in amended_screening.get("gate_rows") or []:
        contract = contracts.get(row.get("rule_id"))
        if contract is None:
            raise ValueError(f"Unknown screening rule during gate amendment: {row.get('rule_id')}")
        row["gate_result"] = _evaluate_stored_evidence(row.get("evidence") or {}, contract)
    inputs = amended_screening.setdefault("manifest", {}).setdefault("inputs", {})
    inputs["constitution_version"] = constitution.version
    inputs["theory_proposal_hash"] = stable_hash(amended_proposal)
    inputs["workflow_id"] = output["workflow_id"]
    inputs["gate_amendment"] = {
        "removed_gates": removed,
        "previous_workflow_id": previous_workflow_id,
        "previous_state_hash": original_state_hash,
        "previous_screening_summary_hash": original_screening_hash,
    }
    amended_screening["passing_pairs"] = [
        {
            "candidate_id": row["candidate_id"],
            "rule_id": row["rule_id"],
            "algorithm": row["algorithm"],
            "parameters": row["parameters"],
        }
        for row in amended_screening.get("gate_rows") or []
        if row["gate_result"]["passed"]
    ]
    return output, amended_screening


def _evaluate_stored_evidence(
    evidence: Dict[str, Any], contract: Dict[str, Any]
) -> Dict[str, Any]:
    gate_result = evaluate_statistical_gates(evidence, contract["gate_thresholds"])
    generation_errors = int(evidence.get("generation_error_count", 0) or 0)
    if generation_errors:
        gate_result = invalidate_generation_errors(gate_result, generation_errors)
    attack_errors = int(evidence.get("robustness_attack_error_count", 0) or 0)
    if "robustness_rate" in contract["gate_thresholds"] and attack_errors:
        gate_result = invalidate_attack_errors(gate_result, attack_errors)
    return gate_result


def finalize_workflow(state: Dict[str, Any]) -> Dict[str, Any]:
    """Export validated and explicitly labeled best-effort rule policies."""
    _require_state(state, "READY_TO_FINALIZE")
    policies = []
    for rule_id, rule_state in state["rules"].items():
        contract = rule_state["rule"]
        profile_metadata = {
            "profile_kind": contract.get("profile_kind", "atomic"),
            "source_rule_ids": list(contract.get("source_rule_ids") or [rule_id]),
            "resolved_rule_id": contract.get("resolved_rule_id", rule_id),
            "objective_counts": copy.deepcopy(contract.get("objective_counts") or {}),
            "objective_priority": list(contract.get("objective_priority") or []),
            "active_gates": list(contract.get("active_gates") or []),
            "reference_prompt_count": int(contract.get("reference_prompt_count", 0)),
        }
        if rule_state["status"] == "DO_NOT_WATERMARK":
            policies.append(
                {
                    "rule_id": rule_id,
                    "watermark_decision": "do_not_watermark",
                    "validation_status": "NOT_APPLICABLE",
                    **profile_metadata,
                }
            )
            continue
        candidate_id = rule_state.get("incumbent_candidate_id")
        attempt = _attempt_by_id(rule_state, candidate_id)
        if attempt is None:
            raise ValueError(f"Rule {rule_id} has no measured incumbent to finalize")
        validated = rule_state["status"] == "VALIDATED"
        policies.append(
            {
                "rule_id": rule_id,
                "watermark_decision": "watermark",
                "validation_status": "VALIDATED" if validated else "BEST_EFFORT",
                "provider_approval_required": not validated,
                "algorithm": attempt["algorithm"],
                "parameters": attempt["parameters"],
                "candidate_id": candidate_id,
                "reference_gate_result": attempt["gate_result"],
                "reference_evidence": attempt["evidence"],
                "agent_review": rule_state["incumbent_review"],
                **profile_metadata,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "PREDEPLOYMENT_POLICY",
        "workflow_id": state["workflow_id"],
        "constitution_version": state["constitution"]["version"],
        "source_bundle_hash": state["source_bundle"]["bundle_hash"],
        "status": "FINALIZED",
        "iterations_used": state["iteration"],
        "reference_binding": copy.deepcopy(state["datasets"]["reference"]),
        "sealed_test_binding": copy.deepcopy(state["datasets"]["test"]),
        "rule_policies": policies,
        "fixed_baselines": copy.deepcopy(state["fixed_baselines"]),
        "created_at": utc_now(),
    }


def build_test_plan(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Create the immutable held-out comparison only after predeployment finalization."""
    if policy.get("artifact_type") != "PREDEPLOYMENT_POLICY" or policy.get("status") != "FINALIZED":
        raise ValueError("A finalized predeployment policy is required")
    watermarked = [
        item for item in policy["rule_policies"] if item["watermark_decision"] == "watermark"
    ]
    all_rule_ids = [item["rule_id"] for item in watermarked]
    arms = []
    for item in watermarked:
        arms.append(
            {
                "name": f"constitutional:{item['rule_id']}",
                "policy_type": "constitutional",
                "rule_ids": [item["rule_id"]],
                "algorithm": item["algorithm"],
                "parameters": item["parameters"],
                "validation_status": item["validation_status"],
            }
        )
    for item in policy.get("fixed_baselines") or []:
        arms.append(
            {
                "name": item["name"],
                "policy_type": "fixed_baseline",
                "rule_ids": all_rule_ids,
                "algorithm": item["algorithm"],
                "parameters": item["parameters"],
            }
        )
    identity = {
        "workflow_id": policy["workflow_id"],
        "test_hash": policy["sealed_test_binding"]["sha256"],
        "arms": arms,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "HELD_OUT_TEST_PLAN",
        "workflow_id": policy["workflow_id"],
        "constitution_version": policy["constitution_version"],
        "dataset_role": "test",
        "test_binding": copy.deepcopy(policy["sealed_test_binding"]),
        "policy_arms": arms,
        "detector_policy": (
            "Use the same detector implementation, key policy, thresholds, and calibration "
            "protocol for every arm; bind configuration-dependent detector parameters to "
            "the corresponding generation configuration."
        ),
        "test_plan_hash": stable_hash(identity),
        "prohibition": "Test outcomes must never update or select a watermark configuration.",
    }


def build_dataset_binding(
    repository_root: str, dataset: Dict[str, Any], expected_role: str
) -> Dict[str, Any]:
    role = str(dataset.get("role") or "")
    if role != expected_role:
        raise ValueError(f"Dataset role must be {expected_role}, got {role or '<missing>'}")
    relative = str(dataset.get("path") or "").strip()
    if not relative or os.path.isabs(relative):
        raise ValueError("Dataset paths must be repository-relative")
    root = os.path.realpath(repository_root)
    path = os.path.realpath(os.path.join(root, relative))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"Dataset path escapes repository root: {relative}")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    sample_count = 0
    with open(path, "rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                sample_count += 1
    return {
        "role": role,
        "path": os.path.relpath(path, root).replace(os.sep, "/"),
        "sha256": f"sha256:{digest.hexdigest()}",
        "sample_count": sample_count,
        "split_name": str(dataset.get("split_name") or role),
    }


def build_reference_rule_contracts(
    repository_root: str,
    reference_binding: Dict[str, Any],
    constitution: CompiledConstitution,
    atomic_only: bool = False,
) -> tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Create atomic and observed-overlap contracts without inspecting the held-out test set."""
    contracts: Dict[str, Dict[str, Any]] = {}
    for rule in constitution.rules:
        aggregate = aggregate_rule_requirements(constitution, [rule.rule_id])
        contracts[rule.rule_id] = _rule_contract(
            constitution=constitution,
            contract_id=rule.rule_id,
            aggregate=aggregate,
            reference_prompt_count=0,
        )

    path = os.path.join(repository_root, reference_binding["path"])
    profile_map: Dict[str, str] = {}
    profile_counts: Dict[str, int] = {}
    observed_aggregates: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise TypeError(f"Reference record {line_number} must be an object")
            raw_rule_ids = item.get("applicable_rule_ids") or []
            if not raw_rule_ids:
                fallback = item.get("expected_rule_id") or item.get("rule_id")
                raw_rule_ids = [fallback] if fallback else []
            if not raw_rule_ids:
                continue
            aggregate = aggregate_rule_requirements(constitution, raw_rule_ids)
            normalized = aggregate["applicable_rule_ids"]
            if not normalized:
                continue
            contract_id = (
                normalized[0]
                if len(normalized) == 1
                else aggregate["profile_id"]
            )
            if atomic_only:
                contract_id = aggregate["resolved_rule_id"]
            raw_profile_id = profile_id(raw_rule_ids)
            existing = profile_map.get(raw_profile_id)
            if existing is not None and existing != contract_id:
                raise ValueError(
                    f"Reference profile {raw_profile_id} maps to conflicting contracts"
                )
            profile_map[raw_profile_id] = contract_id
            profile_counts[contract_id] = profile_counts.get(contract_id, 0) + 1
            observed_aggregates[contract_id] = aggregate

    for contract_id, count in profile_counts.items():
        aggregate = observed_aggregates[contract_id]
        if contract_id not in contracts:
            contracts[contract_id] = _rule_contract(
                constitution=constitution,
                contract_id=contract_id,
                aggregate=aggregate,
                reference_prompt_count=count,
            )
        else:
            contracts[contract_id]["reference_prompt_count"] = count

    return contracts, profile_map


def _rule_contract(
    constitution: CompiledConstitution,
    contract_id: str,
    aggregate: Dict[str, Any],
    reference_prompt_count: int,
) -> Dict[str, Any]:
    source_rule_ids = list(aggregate["applicable_rule_ids"])
    resolved = constitution.rule_by_id(aggregate["resolved_rule_id"])
    relevant_rules = (
        [resolved]
        if aggregate["watermark_decision"] == "do_not_watermark"
        else [
            constitution.rule_by_id(rule_id)
            for rule_id in source_rule_ids
            if constitution.rule_by_id(rule_id).watermark_decision == "watermark"
        ]
    )
    active_objectives: List[str] = []
    for rule in relevant_rules:
        for objective in rule.active_objectives:
            if objective not in active_objectives:
                active_objectives.append(objective)
    active_gates = list(aggregate["active_gates"])
    # Hard gates use union; with rule-specific thresholds, the strictest applicable value applies.
    gate_thresholds = {}
    for name in active_gates:
        values = [rule.gate_thresholds[name] for rule in relevant_rules if name in rule.gate_thresholds]
        if not values or not all(isinstance(v, (int, float)) for v in values):
            gate_thresholds[name] = constitution.provider.gates[name]
        else:
            gate_thresholds[name] = min(values) if name.startswith("max_") else max(values)
    if len(source_rule_ids) == 1:
        contract = constitution.rule_by_id(source_rule_ids[0]).to_dict()
        profile_kind = "atomic"
    else:
        rules_text = "\n".join(
            f"- {rule.rule_id}: {rule.rule_text}"
            for rule in (constitution.rule_by_id(rule_id) for rule_id in source_rule_ids)
        )
        priority = ", ".join(aggregate["objective_priority"]) or "the active hard gates"
        contract = {
            "rule_id": contract_id,
            "rule_index": min(rule.rule_index for rule in relevant_rules),
            "rule_text": (
                "This reference-observed prompt profile is jointly covered by these provider "
                f"rules:\n{rules_text}\nThe provider's {constitution.provider.precedence} "
                f"precedence resolves the watermark action to {resolved.rule_id}. Across the "
                "applicable watermarked rules, repeated objectives rank first; the resulting "
                f"objective priority is: {priority}. All active hard gates remain mandatory."
            ),
            "watermark_decision": aggregate["watermark_decision"],
            "active_gates": active_gates,
            "gate_thresholds": gate_thresholds,
            "active_objectives": active_objectives,
            "precedence": constitution.provider.precedence,
            "compiler_confidence": min(rule.compiler_confidence for rule in relevant_rules),
            "compiler_notes": [
                "Deterministically composed from reference-observed applicability labels; "
                "provider action uses precedence, objective priority uses recurrence, and hard "
                "gates use union."
            ],
            "constitution_version": constitution.version,
        }
        profile_kind = "overlap"

    contract.update(
        {
            "profile_kind": profile_kind,
            "source_rule_ids": source_rule_ids,
            "resolved_rule_id": aggregate["resolved_rule_id"],
            "objective_counts": copy.deepcopy(aggregate["objective_counts"]),
            "objective_priority": list(aggregate["objective_priority"]),
            "reference_prompt_count": int(reference_prompt_count),
        }
    )
    return contract


def validate_reference_evaluation_config(
    repository_root: str,
    proposal: Dict[str, Any],
    evaluation_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Ensure source-grounded proposals can only be screened on their bound reference set."""
    if proposal.get("schema_version") != SCHEMA_VERSION:
        return {}
    dataset = evaluation_config.get("dataset") or {}
    actual = build_dataset_binding(
        repository_root,
        {
            "role": dataset.get("role"),
            "path": dataset.get("path"),
            "split_name": dataset.get("split_name") or dataset.get("name"),
        },
        "reference",
    )
    expected = proposal.get("reference_binding") or {}
    for field in ("role", "path", "sha256", "sample_count"):
        if actual.get(field) != expected.get(field):
            raise ValueError(
                f"Reference dataset binding mismatch for {field}: "
                f"expected={expected.get(field)!r}, actual={actual.get(field)!r}"
            )
    return actual


def validate_parameters(
    parameters: Dict[str, Any],
    schema: Dict[str, Dict[str, Any]],
    algorithm: str,
    require_all: bool = True,
) -> Dict[str, Any]:
    """Generic deterministic legality check; it makes no performance claims."""
    if not isinstance(schema, dict) or not schema:
        raise ValueError(f"{algorithm} requires a non-empty parameter schema")
    unknown = set(parameters) - set(schema)
    if unknown:
        raise ValueError(f"Unsupported {algorithm} parameters: {sorted(unknown)}")
    if require_all:
        missing = set(schema) - set(parameters)
        if missing:
            raise ValueError(f"Missing {algorithm} parameters: {sorted(missing)}")
    output = {}
    for name, value in parameters.items():
        definition = schema[name]
        kind = definition.get("type")
        if kind == "integer":
            if isinstance(value, bool) or int(value) != float(value):
                raise ValueError(f"{algorithm}.{name} must be an integer")
            normalized: Any = int(value)
        elif kind in {"float", "number"}:
            if isinstance(value, bool):
                raise ValueError(f"{algorithm}.{name} must be numeric")
            normalized = float(value)
            if not math.isfinite(normalized):
                raise ValueError(f"{algorithm}.{name} must be finite")
        elif kind == "string":
            if not isinstance(value, str):
                raise ValueError(f"{algorithm}.{name} must be a string")
            normalized = value
        else:
            raise ValueError(f"Unsupported schema type for {algorithm}.{name}: {kind}")
        minimum = definition.get("min", definition.get("minimum"))
        maximum = definition.get("max", definition.get("maximum"))
        if minimum is not None and normalized < minimum:
            raise ValueError(f"{algorithm}.{name} is below its legal minimum")
        if maximum is not None and normalized > maximum:
            raise ValueError(f"{algorithm}.{name} exceeds its legal maximum")
        exclusive_minimum = definition.get("exclusive_min", definition.get("exclusive_minimum"))
        exclusive_maximum = definition.get("exclusive_max", definition.get("exclusive_maximum"))
        if exclusive_minimum is not None and normalized <= exclusive_minimum:
            raise ValueError(f"{algorithm}.{name} must exceed its legal lower bound")
        if exclusive_maximum is not None and normalized >= exclusive_maximum:
            raise ValueError(f"{algorithm}.{name} must be below its legal upper bound")
        choices = definition.get("values", definition.get("enum"))
        if choices is not None and normalized not in choices:
            raise ValueError(f"{algorithm}.{name} is outside its legal values")
        output[name] = normalized
    return output


def _validate_algorithm_analyses(raw: Any, state: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError("algorithm_analysis must be a list")
    by_name = {}
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("Every algorithm analysis must be an object")
        name = str(item.get("algorithm") or "")
        if name in by_name:
            raise ValueError(f"Duplicate algorithm analysis: {name}")
        mechanics = item.get("mechanics")
        effects = item.get("parameter_effects")
        detector_dependencies = item.get("detector_dependencies")
        theoretical_claims = item.get("theoretical_claims")
        limitations = item.get("limitations")
        if not isinstance(mechanics, list) or not mechanics:
            raise ValueError(f"Algorithm analysis for {name} requires mechanics")
        searchable = set(state["parameter_spaces"].get(name, {}))
        if not isinstance(effects, dict):
            raise ValueError(f"Algorithm analysis for {name} requires parameter_effects")
        missing = searchable - set(effects)
        if missing:
            raise ValueError(f"Algorithm analysis for {name} must discuss every searchable parameter; "
                             f"missing={sorted(missing)}, expected exactly={sorted(searchable)}")
        if not isinstance(detector_dependencies, list) or not detector_dependencies:
            raise ValueError(f"Algorithm analysis for {name} requires detector dependencies")
        if not isinstance(theoretical_claims, list) or not theoretical_claims:
            raise ValueError(f"Algorithm analysis for {name} requires theoretical claims")
        if not isinstance(limitations, list) or not limitations:
            raise ValueError(f"Algorithm analysis for {name} requires limitations")
        normalized = copy.deepcopy(item)
        # Discussion of fixed (non-searchable) parameters is kept aside, not rejected.
        normalized["parameter_effects"] = {k: v for k, v in effects.items() if k in searchable}
        extra = {k: v for k, v in effects.items() if k not in searchable}
        if extra:
            normalized["non_searchable_parameter_effects"] = extra
        normalized["source_citations"] = validate_source_citations(
            item.get("source_citations"), state["source_bundle"], name
        )
        by_name[name] = normalized
    expected = set(state["parameter_spaces"])
    if set(by_name) != expected:
        raise ValueError(
            f"Agent must analyze every selected algorithm: expected={sorted(expected)}"
        )
    return [by_name[name] for name in sorted(by_name)]


def _validate_rule_proposals(
    raw: Any, state: Dict[str, Any], unresolved: List[str]
) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError("rule_proposals must be a list")
    by_rule = {}
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("Every rule proposal must be an object")
        rule_id = str(item.get("rule_id") or "")
        if rule_id not in unresolved:
            raise ValueError(f"Agent proposed an inapplicable or frozen rule: {rule_id}")
        if rule_id in by_rule:
            raise ValueError(f"Agent returned multiple proposals for {rule_id}")
        algorithm = str(item.get("algorithm") or "")
        if algorithm not in state["parameter_spaces"]:
            raise ValueError(f"Agent selected an unavailable algorithm: {algorithm}")
        parameters = validate_parameters(
            item.get("parameters") or {},
            state["parameter_spaces"][algorithm],
            algorithm=algorithm,
        )
        candidate_id = stable_hash({"algorithm": algorithm, "parameters": parameters})
        tested = {
            attempt["candidate_id"] for attempt in state["rules"][rule_id]["attempts"]
        }
        if candidate_id in tested:
            raise ValueError(f"Agent repeated an already measured config for {rule_id}")
        rule = state["rules"][rule_id]["rule"]
        active_gates = [
            name for name in rule["active_gates"] if name != "detector_fpr_regimes"
        ]
        priority = list(item.get("gate_priority") or [])
        if len(priority) != len(set(priority)) or set(priority) != set(active_gates):
            raise ValueError(
                f"gate_priority for {rule_id} must contain every active measurable gate once"
            )
        parameter_reasoning = item.get("parameter_reasoning")
        if not isinstance(parameter_reasoning, dict) or set(parameter_reasoning) != set(parameters):
            raise ValueError(f"Proposal for {rule_id} must explain every parameter")
        if any(not str(value).strip() for value in parameter_reasoning.values()):
            raise ValueError(f"Proposal for {rule_id} has empty parameter reasoning")
        tradeoffs = item.get("expected_tradeoffs")
        if not isinstance(tradeoffs, dict):
            raise ValueError(f"Proposal for {rule_id} must assess every active measurable gate")
        allowed_tradeoffs = set(rule["active_gates"])
        missing_tradeoffs = set(active_gates) - set(tradeoffs)
        unknown_tradeoffs = set(tradeoffs) - allowed_tradeoffs
        if missing_tradeoffs or unknown_tradeoffs:
            raise ValueError(
                f"Proposal for {rule_id} has invalid expected_tradeoffs: "
                f"missing={sorted(missing_tradeoffs)}, unknown={sorted(unknown_tradeoffs)}"
            )
        normalized_tradeoffs = {
            name: copy.deepcopy(tradeoffs[name]) for name in active_gates
        }
        theoretical = item.get("theoretical_assessment")
        required_theory_fields = {
            "claims", "assumptions", "unknowns_requiring_reference_validation"
        }
        if not isinstance(theoretical, dict) or set(theoretical) != required_theory_fields:
            raise ValueError(f"Proposal for {rule_id} requires a complete theoretical assessment")
        if any(
            not isinstance(theoretical[name], list) or not theoretical[name]
            for name in required_theory_fields
        ):
            raise ValueError(f"Proposal for {rule_id} has an empty theoretical assessment")
        reasoning = str(item.get("reasoning") or "").strip()
        if not reasoning:
            raise ValueError(f"Proposal for {rule_id} requires reasoning")
        normalized = {
            "rule_id": rule_id,
            "algorithm": algorithm,
            "parameters": parameters,
            "candidate_id": candidate_id,
            "gate_priority": priority,
            "reasoning": reasoning,
            "parameter_reasoning": copy.deepcopy(parameter_reasoning),
            "expected_tradeoffs": normalized_tradeoffs,
            "theoretical_assessment": copy.deepcopy(theoretical),
            "source_citations": validate_source_citations(
                item.get("source_citations"), state["source_bundle"], algorithm
            ),
        }
        by_rule[rule_id] = normalized
    if set(by_rule) != set(unresolved):
        missing = sorted(set(unresolved) - set(by_rule))
        raise ValueError(f"Agent omitted unresolved rules: {missing}")
    return [by_rule[rule_id] for rule_id in unresolved]


def _request_incumbent_reviews(
    state: Dict[str, Any], rule_ids: List[str], agent
) -> Dict[str, Dict[str, Any]]:
    payload = {
        "task": "Choose the best measured incumbent and diagnose the next revision.",
        "provider_constitution": state["constitution"]["provider"],
        "watermark_source": source_bundle_for_agent(state["source_bundle"]),
        "legal_parameter_domains": state["parameter_spaces"],
        "remaining_iterations": state["max_iterations"] - state["iteration"],
        "rules": [
            {
                "rule": state["rules"][rule_id]["rule"],
                "measured_attempts": _attempts_for_agent(state["rules"][rule_id]),
            }
            for rule_id in rule_ids
        ],
        "required_response_schema": {
            "rule_reviews": [
                {
                    "rule_id": "unresolved rule id",
                    "incumbent_candidate_id": "candidate_id from measured_attempts",
                    "assessment": "why this is best under the natural-language priorities",
                    "failed_gate_analysis": {"failed gate": "diagnosis"},
                    "next_iteration_guidance": "specific source-grounded change to test",
                    "source_citations": [
                        {
                            "path": "bundled repository-relative path",
                            "start_line": 1,
                            "end_line": 1,
                            "claim": "claim supported by these lines",
                        }
                    ],
                }
            ]
        },
    }
    def validate(raw):
        reviews = raw.get("rule_reviews")
        if not isinstance(reviews, list):
            raise ValueError("rule_reviews must be a list")
        output = {}
        for item in reviews:
            if not isinstance(item, dict):
                raise TypeError("Every rule review must be an object")
            rule_id = str(item.get("rule_id") or "")
            if rule_id not in rule_ids or rule_id in output:
                raise ValueError(f"Invalid or duplicate reviewed rule: {rule_id}")
            candidate_id = str(item.get("incumbent_candidate_id") or "")
            attempt = _attempt_by_id(state["rules"][rule_id], candidate_id)
            if attempt is None:
                raise ValueError(f"Agent selected an unmeasured incumbent for {rule_id}")
            failed = set(attempt["gate_result"].get("failed_gates") or [])
            analysis = item.get("failed_gate_analysis")
            if not isinstance(analysis, dict) or not failed.issubset(analysis):
                raise ValueError(f"Review for {rule_id} must analyze every failed gate")
            assessment = str(item.get("assessment") or "").strip()
            guidance = str(item.get("next_iteration_guidance") or "").strip()
            if not assessment or not guidance:
                raise ValueError(f"Review for {rule_id} requires assessment and guidance")
            output[rule_id] = {
                "incumbent_candidate_id": candidate_id,
                "assessment": assessment,
                "failed_gate_analysis": copy.deepcopy(analysis),
                "next_iteration_guidance": guidance,
                "source_citations": validate_source_citations(
                    item.get("source_citations"), state["source_bundle"], attempt["algorithm"]
                ),
            }
        if set(output) != set(rule_ids):
            raise ValueError("Agent must review every unresolved rule")
        return output

    output, _ = _complete_with_repair(agent, REVIEW_SYSTEM_PROMPT, payload, validate)
    return output


def _validate_screening_binding(state, proposal, screening):
    if screening.get("status") != "SCREENING_COMPLETE":
        raise ValueError("Reference screening must be complete")
    inputs = (screening.get("manifest") or {}).get("inputs") or {}
    expected_hashes = {proposal.get("proposal_hash"), stable_hash(proposal)}
    if inputs.get("theory_proposal_hash") not in expected_hashes:
        raise ValueError("Screening summary is bound to a different proposal")
    if inputs.get("workflow_id") != state["workflow_id"]:
        raise ValueError("Screening summary is bound to a different workflow")
    if inputs.get("dataset_role") != "reference":
        raise ValueError("Predeployment feedback must come from the reference dataset")
    if inputs.get("dataset_hash") != state["datasets"]["reference"]["sha256"]:
        raise ValueError("Screening summary uses the wrong reference dataset")


def _validate_gate_result(gate_result: Any, rule: Dict[str, Any]) -> None:
    if not isinstance(gate_result, dict) or not isinstance(gate_result.get("passed"), bool):
        raise ValueError("Every screening row requires a boolean gate result")
    decisions = gate_result.get("decisions")
    if not isinstance(decisions, dict):
        raise ValueError("Every screening row requires gate decisions")
    required = set(rule.get("active_gates") or [])
    if not required.issubset(decisions):
        raise ValueError(f"Screening row omits active gates: {sorted(required - set(decisions))}")
    failed = set(gate_result.get("failed_gates") or [])
    if gate_result["passed"] and failed:
        raise ValueError("A passing gate result cannot contain failed gates")
    if gate_result["passed"] and any(not decisions[name].get("passed") for name in required):
        raise ValueError("A passing gate result contains a failed active-gate decision")


def _candidate_batch(proposals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped = {}
    for item in proposals:
        key = item["candidate_id"]
        if key not in grouped:
            grouped[key] = {
                "candidate_id": key,
                "algorithm": item["algorithm"],
                "parameters": item["parameters"],
                "intended_rule_ids": [],
            }
        grouped[key]["intended_rule_ids"].append(item["rule_id"])
    return list(grouped.values())


def _attempts_for_agent(rule_state: Dict[str, Any]) -> Dict[str, Any]:
    attempts = []
    for attempt in rule_state["attempts"]:
        attempts.append(
            {
                "iteration": attempt["iteration"],
                "candidate_id": attempt["candidate_id"],
                "algorithm": attempt["algorithm"],
                "parameters": attempt["parameters"],
                "gate_priority": attempt["gate_priority"],
                "gate_result": attempt["gate_result"],
                "evidence": _compact_evidence(attempt.get("evidence") or {}),
            }
        )
    return {
        "incumbent_candidate_id": rule_state.get("incumbent_candidate_id"),
        "incumbent_review": rule_state.get("incumbent_review"),
        "attempts": attempts,
    }


def _compact_evidence(evidence: Dict[str, Any]) -> Dict[str, Any]:
    omitted = {"source_row"}
    return {key: value for key, value in evidence.items() if key not in omitted}


def _attempt_by_id(rule_state: Dict[str, Any], candidate_id: Optional[str]):
    for attempt in rule_state.get("attempts") or []:
        if attempt.get("candidate_id") == candidate_id:
            return attempt
    return None


def _rule_ids_with_status(state: Dict[str, Any], status: str) -> List[str]:
    return [
        rule_id for rule_id, rule_state in state["rules"].items()
        if rule_state["status"] == status
    ]


def _require_state(state: Dict[str, Any], expected_status: str) -> None:
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported predeployment state schema")
    if state.get("status") != expected_status:
        raise ValueError(
            f"Workflow must be {expected_status}, got {state.get('status')}"
        )
