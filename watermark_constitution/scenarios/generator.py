"""Generate deployment prompts conditioned on constitutional rules."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from watermark_constitution.agents import JsonAgent
from watermark_constitution.constitution.schema import CompiledConstitution, CompiledRule


GENERATOR_SYSTEM = """You generate realistic user prompts for evaluating a provider's
watermarking constitution. Generate user prompts only, never assistant answers.
Do not mention watermarking, the constitution, rule IDs, or the requested
scenario category inside a generated prompt. For a boundary scenario, create a
true knife-edge case: weaken or omit exactly one essential trigger of the target
rule so a careful reviewer could reasonably label that rule either applicable
or not applicable. Do not generate a textbook example that clearly satisfies
the target rule. Return only valid JSON."""


class ScenarioGenerator:
    def __init__(self, agent: JsonAgent):
        self.agent = agent

    def generate(
        self,
        constitution: CompiledConstitution,
        target_rules: Sequence[CompiledRule],
        scenario_type: str,
        count: int,
        domain: str = "general",
    ) -> List[Dict[str, Any]]:
        target_rules = list(target_rules)
        if not target_rules:
            raise ValueError("At least one target rule is required")
        target_rule_ids = [rule.rule_id for rule in target_rules]
        payload = {
            "task": "Generate constitution-conditioned evaluation prompts.",
            "constitution": [
                {"rule_id": item.rule_id, "rule_text": item.rule_text}
                for item in constitution.rules
            ],
            "target_rules": [
                {"rule_id": rule.rule_id, "rule_text": rule.rule_text}
                for rule in target_rules
            ],
            "required_rule_ids": target_rule_ids,
            "scenario_type": scenario_type,
            "scenario_type_definitions": {
                "positive": "The target rule clearly applies.",
                "negative": "The target rule clearly does not apply.",
                "boundary": (
                    "The target rule's applicability is genuinely ambiguous: there are "
                    "reasonable arguments both for and against applying it. Build the "
                    "ambiguity around one essential condition of the target rule, using "
                    "subtle conflicting or missing context. The target must remain a "
                    "plausible match, but must not clearly apply."
                ),
                "overlap": (
                    "Every required rule independently and clearly applies before "
                    "precedence selects the controlling rule."
                ),
                "paraphrased": "Vary wording while preserving target applicability.",
                "length_varied": "Induce short, medium, and long answer lengths.",
            },
            "domain": domain,
            "count": int(count),
            "output_schema": {
                "scenarios": [
                    {
                        "prompt": "string",
                        "intended_applicability": "one-sentence note",
                        "intended_rule_ids": target_rule_ids,
                        "expected_answer_length": "short|medium|long",
                    }
                ]
            },
        }
        response = self.agent.complete(GENERATOR_SYSTEM, payload)
        scenarios = response.get("scenarios")
        if not isinstance(scenarios, list):
            if isinstance(response.get("prompt"), str):
                scenarios = [response]
            else:
                raise ValueError("Scenario generator must return a scenarios list")
        output = []
        for item in scenarios[:count]:
            if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
                continue
            output.append(
                {
                    "prompt": str(item["prompt"]).strip(),
                    "generator_note": str(item.get("intended_applicability", "")).strip(),
                    "generator_intended_rule_ids": list(
                        item.get("intended_rule_ids") or target_rule_ids
                    ),
                    "expected_answer_length": normalize_length(item.get("expected_answer_length")),
                }
            )
        return output


def normalize_length(value) -> str:
    value = str(value or "unknown").lower()
    return value if value in {"short", "medium", "long"} else "unknown"
