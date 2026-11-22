"""Revise generated prompts using an applicability critique."""

from __future__ import annotations

from typing import Dict, Sequence

from watermark_constitution.agents import JsonAgent
from watermark_constitution.constitution.schema import CompiledConstitution, CompiledRule


REVISER_SYSTEM = """Revise a user prompt so it realistically exercises the requested
constitutional scenario. Preserve natural user language. Do not mention the
constitution, watermarking, rule IDs, or this critique. Follow the revision
objective exactly. For a boundary scenario, change the minimum context needed
to make the target rule genuinely debatable; do not merely paraphrase the same
clear example. Return only valid JSON."""


class ScenarioReviser:
    def __init__(self, agent: JsonAgent):
        self.agent = agent

    def revise(
        self,
        constitution: CompiledConstitution,
        target_rules: Sequence[CompiledRule],
        prompt: str,
        scenario_type: str,
        critique: Dict,
    ) -> str:
        payload = {
            "task": "Revise the candidate prompt.",
            "candidate_prompt": prompt,
            "target_rules": [
                {"rule_id": rule.rule_id, "rule_text": rule.rule_text}
                for rule in target_rules
            ],
            "required_rule_ids": [rule.rule_id for rule in target_rules],
            "scenario_type": scenario_type,
            "constitution": [
                {"rule_id": item.rule_id, "rule_text": item.rule_text}
                for item in constitution.rules
            ],
            "critique": critique,
            "revision_objective": revision_objective(
                scenario_type,
                [rule.rule_id for rule in target_rules],
                critique,
            ),
            "output_schema": {"prompt": "revised user prompt"},
        }
        response = self.agent.complete(REVISER_SYSTEM, payload)
        revised = str(response.get("prompt", "")).strip()
        if not revised:
            raise ValueError("Scenario reviser returned an empty prompt")
        return revised


def revision_objective(
    scenario_type: str,
    target_rule_ids: Sequence[str],
    critique: Dict,
) -> str:
    labels = critique.get("rule_applicability") or {}
    if scenario_type != "boundary":
        return str(critique.get("revision_instruction", "")).strip() or (
            "Make the prompt satisfy the requested scenario while preserving realism."
        )

    target_rule_id = target_rule_ids[0]
    label = labels.get(target_rule_id, "not_applicable")
    rationale = str(critique.get("rationale", "")).strip()
    if label == "clear":
        action = (
            "The target currently applies clearly. Weaken or omit exactly one essential "
            "trigger, or add one credible conflicting signal, while keeping the target "
            "a plausible interpretation."
        )
    elif label == "not_applicable":
        action = (
            "The target currently does not apply. Add one subtle cue supporting the "
            "target, but leave one essential trigger unresolved so it is not a clear match."
        )
    else:
        action = (
            "The target is already labeled ambiguous. Preserve that exact ambiguity and "
            "only repair realism or consistency problems identified by the critic."
        )
    return f"{action} Critic rationale: {rationale or 'No rationale supplied.'}"
