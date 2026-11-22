"""Compile natural-language provider rules into reviewable internal records."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

from watermark_constitution.artifacts import stable_hash
from watermark_constitution.constitution.schema import (
    CompiledConstitution,
    CompiledRule,
    ProviderConstitution,
)


ROBUSTNESS_TERMS = ("robust", "paraphras", "rewrite attack", "post-edit")
UNDETECTABILITY_TERMS = (
    "stealth",
    "public undetect",
    "distinguish",
    "hard to identify",
)
DISTORTION_TERMS = ("distortion", "distortion-free", "low distortion")
CORRECTNESS_TERMS = (
    "deterministic",
    "medical",
    "financial",
    "correctness",
    "accuracy",
    "factual",
)


def compile_constitution(
    provider: ProviderConstitution,
    interpretations: Optional[Dict[str, Dict[str, Any]]] = None,
) -> CompiledConstitution:
    """Compile rules without replacing or mutating their natural-language text."""
    interpretations = interpretations or {}
    compiled: List[CompiledRule] = []
    for index, rule in enumerate(provider.rules):
        if not rule.enabled:
            continue
        interpretation = interpretations.get(rule.rule_id, {})
        compiled.append(compile_rule(provider, rule.rule_id, rule.text, index, interpretation,
                                     gate_overrides=rule.gate_overrides))

    payload = {
        "provider_version": provider.version,
        "rules": [
            {
                key: value
                for key, value in rule.to_dict().items()
                if key != "constitution_version"
            }
            for rule in compiled
        ],
    }
    version = stable_hash(payload)
    compiled = [replace(rule, constitution_version=version) for rule in compiled]
    return CompiledConstitution(
        provider=provider,
        rules=compiled,
        version=version,
    )


def compile_rule(
    provider: ProviderConstitution,
    rule_id: str,
    text: str,
    index: int,
    interpretation: Dict[str, Any],
    gate_overrides: Optional[Dict[str, Any]] = None,
) -> CompiledRule:
    lowered = text.lower()
    inferred_decision = "do_not_watermark" if is_no_watermark_rule(lowered) else "watermark"
    decision = str(interpretation.get("watermark_decision", inferred_decision))
    if decision not in {"watermark", "do_not_watermark"}:
        raise ValueError(f"Invalid watermark decision for {rule_id}: {decision}")

    inferred_objectives = infer_objectives(lowered, decision)
    objectives = list(interpretation.get("active_objectives") or inferred_objectives)
    active_gates = gates_for_objectives(provider.gates, objectives, decision)
    if interpretation.get("active_gates") is not None:
        active_gates = list(interpretation["active_gates"])
        unknown = [name for name in active_gates if name not in provider.gates]
        if unknown:
            raise ValueError(f"Rule {rule_id} references undefined gates: {unknown}")

    confidence = float(interpretation.get("confidence", 0.8 if inferred_decision == decision else 0.5))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Compiler confidence for {rule_id} must be in [0, 1]")
    notes = list(interpretation.get("notes") or [])
    if not interpretation:
        notes.append("Deterministic baseline interpretation; review before the main run.")

    return CompiledRule(
        rule_id=rule_id,
        rule_index=index,
        rule_text=text,
        watermark_decision=decision,
        active_gates=active_gates,
        gate_thresholds={
            **{name: (gate_overrides or {}).get(name, provider.gates[name]) for name in active_gates},
            # Test semantics for the empirical-FPR gate travel with the rule (not an active gate).
            **({"fpr_gate_test": provider.gates["fpr_gate_test"]}
               if "fpr_gate_test" in provider.gates and "max_empirical_fpr" in active_gates else {}),
        },
        active_objectives=objectives,
        precedence=provider.precedence,
        compiler_confidence=confidence,
        compiler_notes=notes,
        constitution_version=provider.version,
    )


def infer_objectives(text: str, decision: str) -> List[str]:
    if decision == "do_not_watermark":
        return ["routing", "task_quality"]
    objectives = ["detectability", "quality"]
    if contains_any(text, ROBUSTNESS_TERMS):
        objectives.append("robustness")
    if contains_any(text, UNDETECTABILITY_TERMS):
        objectives.append("public_undetectability")
    if contains_any(text, DISTORTION_TERMS):
        objectives.append("low_distortion")
    if contains_any(text, CORRECTNESS_TERMS):
        objectives.append("task_correctness")
    return objectives


def gates_for_objectives(
    provider_gates: Dict[str, Any],
    objectives: List[str],
    decision: str,
) -> List[str]:
    if decision == "do_not_watermark":
        return [
            name
            for name in ("max_accidental_watermark_rate", "task_accuracy")
            if name in provider_gates
        ]

    names = []
    for name in (
        "detection_rate",
        "detector_fpr_regimes",
        "max_empirical_fpr",
        "max_fpr_upper_bound",
        "quality_pass_rate",
    ):
        if name in provider_gates:
            names.append(name)
    if "robustness" in objectives and "robustness_rate" in provider_gates:
        names.append("robustness_rate")
    # Every watermarked rule has a quality objective; when the provider declares the judged
    # task_accuracy gate, it applies to all of them, not only rules that mention correctness.
    if ("task_correctness" in objectives or "quality" in objectives) and "task_accuracy" in provider_gates:
        names.append("task_accuracy")
    if "public_undetectability" in objectives and "max_public_distinguishability" in provider_gates:
        names.append("max_public_distinguishability")
    return names


def is_no_watermark_rule(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "do not watermark",
            "don't watermark",
            "must not watermark",
            "without a watermark",
            "no watermark",
        )
    )


def contains_any(text: str, terms) -> bool:
    return any(term in text for term in terms)
