"""Schemas for provider constitutions and their compiled representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from watermark_constitution.artifacts import load_structured, stable_hash


RATE_GATES = {
    "detection_rate",
    "max_empirical_fpr",
    "max_fpr_upper_bound",
    "quality_pass_rate",
    "robustness_rate",
    "task_accuracy",
    "max_public_distinguishability",
    "max_accidental_watermark_rate",
}


@dataclass(frozen=True)
class ProviderRule:
    rule_id: str
    text: str
    enabled: bool = True
    # Rule-specific gate thresholds that replace the constitution-wide value for this rule only.
    gate_overrides: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        if not value["gate_overrides"]:  # Keeps the version hash of constitutions without overrides.
            value.pop("gate_overrides")
        return value


@dataclass(frozen=True)
class ProviderConstitution:
    watermarks: List[str]
    rules: List[ProviderRule]
    gates: Dict[str, Any]
    verification_agent: Dict[str, Any] = field(default_factory=dict)
    monitoring_agent: Dict[str, Any] = field(default_factory=dict)
    scenario_generator: Dict[str, Any] = field(default_factory=dict)
    applicability_critic: Dict[str, Any] = field(default_factory=dict)
    precedence: str = "first_applicable"
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: str = ""

    def to_dict(self, include_version: bool = True) -> Dict[str, Any]:
        value = {
            "watermarks": list(self.watermarks),
            "rules": [rule.to_dict() for rule in self.rules],
            "gates": dict(self.gates),
            "verification_agent": dict(self.verification_agent),
            "monitoring_agent": dict(self.monitoring_agent),
            "scenario_generator": dict(self.scenario_generator),
            "applicability_critic": dict(self.applicability_critic),
            "precedence": self.precedence,
            "metadata": dict(self.metadata),
        }
        if include_version:
            value["version"] = self.version
        return value

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ProviderConstitution":
        if not isinstance(raw, dict):
            raise TypeError("Provider constitution must be an object")
        watermarks = raw.get("watermarks") or raw.get("watermark")
        if isinstance(watermarks, str):
            watermarks = [watermarks]
        if not watermarks or not all(isinstance(item, str) and item.strip() for item in watermarks):
            raise ValueError("At least one watermark algorithm is required")

        raw_rules = raw.get("rules")
        if not isinstance(raw_rules, list) or not raw_rules:
            raise ValueError("At least one natural-language rule is required")
        rules: List[ProviderRule] = []
        seen_ids = set()
        for index, item in enumerate(raw_rules):
            if isinstance(item, str):
                text = item.strip()
                rule_id = f"rule_{index + 1:02d}"
                enabled = True
                overrides = {}
            elif isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                rule_id = str(item.get("id") or item.get("rule_id") or f"rule_{index + 1:02d}")
                enabled = bool(item.get("enabled", True))
                overrides = dict(item.get("gate_overrides") or {})
            else:
                raise TypeError(f"Rule {index} must be text or an object")
            if not text:
                raise ValueError(f"Rule {index} has empty text")
            if rule_id in seen_ids:
                raise ValueError(f"Duplicate rule id: {rule_id}")
            seen_ids.add(rule_id)
            rules.append(ProviderRule(rule_id=rule_id, text=text, enabled=enabled, gate_overrides=overrides))

        gates = dict(raw.get("gates") or {})
        validate_gates(gates)
        for rule in rules:
            unknown = sorted(set(rule.gate_overrides) - set(gates))
            if unknown:
                raise ValueError(f"Rule {rule.rule_id} overrides undefined gates: {unknown}")
            validate_gates({**gates, **rule.gate_overrides})
        precedence = str(raw.get("precedence", "first_applicable"))
        if precedence not in {"first_applicable", "most_specific"}:
            raise ValueError(f"Unsupported rule precedence: {precedence}")

        provisional = cls(
            watermarks=list(dict.fromkeys(item.strip() for item in watermarks)),
            rules=rules,
            gates=gates,
            verification_agent=normalize_agent(raw.get("verification_agent")),
            monitoring_agent=normalize_agent(raw.get("monitoring_agent")),
            scenario_generator=normalize_agent(raw.get("scenario_generator")),
            applicability_critic=normalize_agent(raw.get("applicability_critic")),
            precedence=precedence,
            metadata=dict(raw.get("metadata") or {}),
        )
        version = stable_hash(provisional.to_dict(include_version=False))
        return cls(**{**provisional.__dict__, "version": version})


@dataclass(frozen=True)
class CompiledRule:
    rule_id: str
    rule_index: int
    rule_text: str
    watermark_decision: str
    active_gates: List[str]
    gate_thresholds: Dict[str, Any]
    active_objectives: List[str]
    precedence: str
    compiler_confidence: float
    compiler_notes: List[str]
    constitution_version: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CompiledConstitution:
    provider: ProviderConstitution
    rules: List[CompiledRule]
    version: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider.to_dict(),
            "rules": [rule.to_dict() for rule in self.rules],
            "version": self.version,
        }

    def rule_by_id(self, rule_id: str) -> CompiledRule:
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        raise KeyError(f"Unknown constitution rule: {rule_id}")


def normalize_agent(value: Optional[Any]) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return {"type": "huggingface", "model_name_or_path": value}
    if not isinstance(value, dict):
        raise TypeError("Agent configuration must be a model name or object")
    return dict(value)


def validate_gates(gates: Dict[str, Any]) -> None:
    for name, value in gates.items():
        if name == "detector_fpr_regimes":
            if not isinstance(value, list) or not value:
                raise ValueError("detector_fpr_regimes must be a non-empty list")
            for regime in value:
                validate_rate(name, regime, exclusive_zero=True)
        elif name in RATE_GATES:
            validate_rate(name, value)
        elif name in {"global_ppl_base", "max_mean_ppl"}:
            if float(value) <= 0:
                raise ValueError(f"{name} must be positive")
        elif name == "fpr_gate_test":
            if value not in ("binomial",):
                raise ValueError("fpr_gate_test must be 'binomial'")
        else:
            raise ValueError(f"Unsupported provider gate: {name}")


def validate_rate(name: str, value: Any, exclusive_zero: bool = False) -> None:
    numeric = float(value)
    lower_ok = numeric > 0.0 if exclusive_zero else numeric >= 0.0
    if not lower_ok or numeric > 1.0:
        left = "(0" if exclusive_zero else "[0"
        raise ValueError(f"{name} must be in {left}, 1]")


def load_provider_constitution(path: str) -> ProviderConstitution:
    return ProviderConstitution.from_dict(load_structured(path))
