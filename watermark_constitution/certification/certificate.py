"""Versioned finite-set certificates for deployment enforcement."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from watermark_constitution.artifacts import stable_hash, utc_now
from watermark_constitution.constitution.schema import CompiledRule


CERTIFICATE_SCHEMA_VERSION = "1.1"


def issue_certificate(
    rule: CompiledRule,
    configurations: Iterable[Dict[str, Any]],
    theoretical_analysis: Dict[str, Any],
    valid_for: Dict[str, Any],
    fallback: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    configurations = list(configurations)
    if rule.watermark_decision == "watermark" and not configurations:
        raise ValueError("A watermark certificate needs at least one passing configuration")
    body = {
        "schema_version": CERTIFICATE_SCHEMA_VERSION,
        "rule_id": rule.rule_id,
        "rule_text": rule.rule_text,
        "decision": rule.watermark_decision,
        "certified_configurations": configurations,
        "active_gates": dict(rule.gate_thresholds),
        "theoretical_analysis": theoretical_analysis,
        "valid_for": dict(valid_for),
        "fallback": dict(fallback or select_fallback(configurations)),
        "constitution_version": rule.constitution_version,
        "status": "CERTIFIED",
        "issued_at": utc_now(),
        "metadata": dict(metadata or {}),
    }
    body["certificate_id"] = stable_hash(body)
    validate_certificate(body)
    return body


def issue_no_watermark_certificate(
    rule: CompiledRule,
    valid_for: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return issue_certificate(
        rule=rule,
        configurations=[],
        theoretical_analysis={"status": "not_applicable"},
        valid_for=valid_for,
        fallback={"decision": "do_not_watermark"},
        metadata=metadata,
    )


def issue_infeasible_certificate(
    rule: CompiledRule,
    attempts: List[Dict[str, Any]],
    reason: str,
    valid_for: Dict[str, Any],
) -> Dict[str, Any]:
    body = {
        "schema_version": CERTIFICATE_SCHEMA_VERSION,
        "rule_id": rule.rule_id,
        "rule_text": rule.rule_text,
        "decision": rule.watermark_decision,
        "active_gates": dict(rule.gate_thresholds),
        "attempts": attempts,
        "reason": reason,
        "valid_for": dict(valid_for),
        "constitution_version": rule.constitution_version,
        "status": "INFEASIBLE",
        "issued_at": utc_now(),
    }
    body["certificate_id"] = stable_hash(body)
    return body


def issue_best_effort_certificate(
    rule: CompiledRule,
    configurations: Iterable[Dict[str, Any]],
    attempts: List[Dict[str, Any]],
    reason: str,
    valid_for: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Record the closest measured actions without mislabeling them certified."""
    configurations = list(configurations)
    if rule.watermark_decision != "watermark" or not configurations:
        raise ValueError("A best-effort watermark policy needs measured configurations")
    body = {
        "schema_version": CERTIFICATE_SCHEMA_VERSION,
        "rule_id": rule.rule_id,
        "rule_text": rule.rule_text,
        "decision": rule.watermark_decision,
        "certified_configurations": [],
        "best_effort_configurations": configurations,
        "active_gates": dict(rule.gate_thresholds),
        "attempts": attempts,
        "reason": reason,
        "valid_for": dict(valid_for),
        "fallback": select_fallback(configurations),
        "constitution_version": rule.constitution_version,
        "status": "BEST_EFFORT_UNSATISFIED",
        "provider_override_required": True,
        "issued_at": utc_now(),
        "metadata": dict(metadata or {}),
    }
    body["certificate_id"] = stable_hash(body)
    validate_certificate(body)
    return body


def validate_certificate(certificate: Dict[str, Any]) -> Dict[str, Any]:
    required = {
        "certificate_id",
        "rule_id",
        "decision",
        "active_gates",
        "valid_for",
        "constitution_version",
        "status",
    }
    missing = sorted(required - set(certificate))
    if missing:
        raise ValueError(f"Certificate is missing fields: {missing}")
    if certificate["status"] not in {
        "CERTIFIED",
        "BEST_EFFORT_UNSATISFIED",
        "INFEASIBLE",
        "EXPIRED",
    }:
        raise ValueError(f"Invalid certificate status: {certificate['status']}")
    if certificate["decision"] not in {"watermark", "do_not_watermark"}:
        raise ValueError(f"Invalid certificate decision: {certificate['decision']}")
    configurations = certificate.get("certified_configurations", [])
    if certificate["status"] == "CERTIFIED" and certificate["decision"] == "watermark" and not configurations:
        raise ValueError("Certified watermark action has no configurations")
    if certificate["status"] == "BEST_EFFORT_UNSATISFIED":
        if not certificate.get("provider_override_required"):
            raise ValueError("Best-effort deployment must require explicit provider approval")
        if not certificate.get("best_effort_configurations"):
            raise ValueError("Best-effort policy has no measured configurations")
    return certificate


def available_configurations(certificate: Dict[str, Any]) -> List[Dict[str, Any]]:
    if certificate.get("status") == "CERTIFIED":
        return list(certificate.get("certified_configurations") or [])
    if certificate.get("status") == "BEST_EFFORT_UNSATISFIED":
        return list(certificate.get("best_effort_configurations") or [])
    return []


def select_fallback(configurations: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not configurations:
        return {}
    ranked = sorted(
        configurations,
        key=lambda item: (
            float((item.get("evidence", {}).get("detection") or {}).get("rate") or 0.0),
            float((item.get("evidence", {}).get("robustness") or {}).get("rate") or 0.0),
        ),
        reverse=True,
    )
    selected = ranked[0]
    return {
        "algorithm": selected["algorithm"],
        "parameters": selected["parameters"],
        "reason": "maximum measured detection and robustness margin",
    }
