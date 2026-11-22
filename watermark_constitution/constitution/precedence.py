"""Ordered rule resolution shared by the critic and deployment monitor."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from watermark_constitution.constitution.schema import CompiledConstitution, CompiledRule


def resolve_rule(
    constitution: CompiledConstitution,
    applicable_rule_ids: Iterable[str],
) -> Optional[CompiledRule]:
    applicable = set(applicable_rule_ids)
    candidates = [rule for rule in constitution.rules if rule.rule_id in applicable]
    if not candidates:
        return None
    if constitution.provider.precedence == "first_applicable":
        return min(candidates, key=lambda rule: rule.rule_index)
    return max(candidates, key=lambda rule: (len(rule.rule_text), -rule.rule_index))


def validate_applicability(
    constitution: CompiledConstitution,
    applicable_rule_ids: List[str],
    expected_rule_id: Optional[str],
) -> Dict[str, object]:
    known = {rule.rule_id for rule in constitution.rules}
    unknown = [rule_id for rule_id in applicable_rule_ids if rule_id not in known]
    if unknown:
        raise ValueError(f"Unknown applicable rules: {unknown}")
    resolved = resolve_rule(constitution, applicable_rule_ids)
    resolved_id = resolved.rule_id if resolved else None
    return {
        "resolved_rule_id": resolved_id,
        "matches_expected": resolved_id == expected_rule_id,
        "ambiguous": len(applicable_rule_ids) > 1,
    }
