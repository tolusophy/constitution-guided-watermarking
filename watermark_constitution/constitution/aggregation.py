"""Deterministic aggregation for prompts covered by multiple constitution rules."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

from watermark_constitution.constitution.precedence import resolve_rule
from watermark_constitution.constitution.schema import CompiledConstitution, CompiledRule


OBJECTIVE_TERMS = {
    "quality": ("quality", "fluen", "natural text", "naturalness"),
    "robustness": ("robust", "paraphras", "rewrite attack", "post-edit"),
    "detectability": ("detectab", "detection rate"),
    "low_distortion": ("distortion", "distortion-free"),
    "public_undetectability": (
        "stealth",
        "public undetect",
        "distinguish",
        "hard to identify",
    ),
    "task_correctness": ("correctness", "accuracy", "factual"),
}


def aggregate_rule_requirements(
    constitution: CompiledConstitution,
    applicable_rule_ids: Iterable[str],
) -> Dict[str, Any]:
    """Combine applicable rules without allowing majority voting to remove hard gates."""
    normalized_ids, removed_catch_all = normalize_applicable_rule_ids(
        constitution, applicable_rule_ids
    )
    resolved = resolve_rule(constitution, normalized_ids)
    if resolved is None:
        return {
            "applicable_rule_ids": [],
            "removed_catch_all_rule_ids": removed_catch_all,
            "resolved_rule_id": None,
            "watermark_decision": None,
            "objective_counts": {},
            "objective_priority": [],
            "active_gates": [],
            "profile_id": "profile__none",
        }

    candidates = [
        constitution.rule_by_id(rule_id)
        for rule_id in normalized_ids
    ]
    if resolved.watermark_decision == "do_not_watermark":
        relevant = [resolved]
    else:
        relevant = [
            rule for rule in candidates if rule.watermark_decision == "watermark"
        ]

    counts: Counter[str] = Counter()
    tie_break: Dict[str, Tuple[int, int, str]] = {}
    for rule in relevant:
        for rank, objective in enumerate(explicit_objective_priority(rule)):
            counts[objective] += 1
            tie_break[objective] = min(
                tie_break.get(objective, (10**9, 10**9, objective)),
                (rule.rule_index, rank, objective),
            )
    priority = sorted(
        counts,
        key=lambda objective: (-counts[objective], tie_break[objective]),
    )

    active_gates: List[str] = []
    for rule in relevant:
        for gate in rule.active_gates:
            if gate not in active_gates:
                active_gates.append(gate)

    return {
        "applicable_rule_ids": normalized_ids,
        "removed_catch_all_rule_ids": removed_catch_all,
        "resolved_rule_id": resolved.rule_id,
        "watermark_decision": resolved.watermark_decision,
        "objective_counts": dict(counts),
        "objective_priority": priority,
        "active_gates": active_gates,
        "profile_id": profile_id(normalized_ids),
    }


def normalize_applicable_rule_ids(
    constitution: CompiledConstitution,
    applicable_rule_ids: Iterable[str],
) -> Tuple[List[str], List[str]]:
    known = {rule.rule_id for rule in constitution.rules}
    supplied = list(dict.fromkeys(str(rule_id) for rule_id in applicable_rule_ids))
    unknown = sorted(set(supplied) - known)
    if unknown:
        raise ValueError(f"Unknown applicable rules: {unknown}")
    ordered = [
        rule.rule_id for rule in constitution.rules if rule.rule_id in set(supplied)
    ]
    specific = [
        rule_id
        for rule_id in ordered
        if not is_catch_all_rule(constitution.rule_by_id(rule_id))
    ]
    if not specific:
        return ordered, []
    removed = [
        rule_id
        for rule_id in ordered
        if is_catch_all_rule(constitution.rule_by_id(rule_id))
    ]
    return specific, removed


def explicit_objective_priority(rule: CompiledRule) -> List[str]:
    """Extract explicitly named properties in their natural-language order."""
    text = rule.rule_text.lower()
    located = []
    for objective, terms in OBJECTIVE_TERMS.items():
        positions = [text.find(term) for term in terms if text.find(term) >= 0]
        if positions and objective in rule.active_objectives:
            located.append((min(positions), objective))
    located.sort(key=lambda item: (item[0], item[1]))
    return [objective for _, objective in located]


def is_catch_all_rule(rule: CompiledRule) -> bool:
    text = rule.rule_text.lower()
    return "all other" in text or "otherwise" in text


def profile_id(applicable_rule_ids: Iterable[str]) -> str:
    values = sorted(set(applicable_rule_ids))
    return "profile__" + "__".join(values) if values else "profile__none"
