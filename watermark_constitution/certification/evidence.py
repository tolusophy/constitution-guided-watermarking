"""Translate policy-evaluator rows into rule-specific certificate evidence."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from watermark_constitution.certification.certificate import (
    issue_certificate,
    issue_infeasible_certificate,
    issue_no_watermark_certificate,
)
from watermark_constitution.certification.registry import AlgorithmRegistry
from watermark_constitution.certification.statistics import (
    evaluate_statistical_gates,
    normalize_evidence,
)
from watermark_constitution.constitution.schema import CompiledConstitution, CompiledRule


def evidence_from_policy_row(row: Dict[str, Any]) -> Dict[str, Any]:
    generated = int(row.get("generated_count", row.get("prompt_count", 0)) or 0)
    attempted = int(row.get("prompt_count", generated) or generated)
    generation_errors = int(row.get("error_count", max(0, attempted - generated)) or 0)
    calibration = (row.get("detector") or {}).get("calibration") or {}
    held_out_count = int(calibration.get("held_out_sample_count", 0) or 0)
    false_positive = false_positive_summary(row, calibration, held_out_count)
    evidence = {
        "detection_hits": count_from_rate(row.get("detection_rate"), generated),
        "detection_trials": attempted,
        "quality_hits": count_from_rate(row.get("quality_pass_rate"), generated),
        "quality_trials": attempted if row.get("quality_pass_rate") is not None else 0,
        # A multi-attack robustness gate is evaluated on the weakest channel.
        # Aggregate attack performance remains in source_row for reporting.
        "robustness_hits": int(
            row.get("robustness_worst_attack_hits", row.get("robustness_hits", 0))
            or 0
        ),
        "robustness_trials": int(
            row.get("robustness_worst_attack_trials", row.get("robustness_trials", 0))
            or 0
        ),
        "robustness_worst_case_hits": int(
            row.get("robustness_worst_case_hits", 0) or 0
        ),
        "robustness_prompt_trials": int(row.get("robustness_prompt_trials", 0) or 0),
        "false_positive": false_positive,
        "task_correct_hits": int(row.get("task_correct_hits", 0) or 0),
        "task_trials": int(row.get("task_trials", 0) or 0),
        "distinguishability_proxy": row.get("distinguishability_proxy"),
        "quality_threshold": row.get("quality_threshold"),
        "mean_ppl": row.get("mean_ppl"),
        "max_ppl": row.get("max_ppl"),
        "detector_fpr_regimes": calibration.get("target_false_positive_rates", []),
        "false_positive_by_fpr_regime": calibration.get("regimes", []),
        "robustness_by_attack": dict(row.get("robustness_by_attack") or {}),
        "robustness_worst_attack_name": row.get("robustness_worst_attack_name"),
        "robustness_aggregate_rate": row.get("post_attack_detection_rate"),
        "robustness_attack_error_count": int(
            row.get("robustness_attack_error_count", 0) or 0
        ),
        "generation_error_count": generation_errors,
        "source_row": row,
    }
    return normalize_evidence(evidence)


def false_positive_summary(
    row: Dict[str, Any],
    calibration: Dict[str, Any],
    held_out_count: int,
) -> Dict[str, Any]:
    rate = row.get("false_positive_rate")
    if rate is None:
        rate = calibration.get("held_out_false_positive_rate")
    upper = row.get("false_positive_upper_bound")
    if upper is None:
        upper = calibration.get("held_out_false_positive_upper_bound")
    if rate is not None or upper is not None:
        return {
            "successes": calibration.get("held_out_false_positive_count"),
            "trials": held_out_count,
            "rate": rate,
            "lower_bound": calibration.get("held_out_false_positive_lower_bound"),
            "upper_bound": upper,
            "confidence": 0.95,
            "method": calibration.get(
                "held_out_confidence_method", "worst_regime_wilson"
            ),
        }
    return {
        "successes": int(calibration.get("held_out_false_positive_count", 0) or 0),
        "trials": held_out_count,
    }


def evaluate_policy_row(row: Dict[str, Any], rule: CompiledRule) -> Dict[str, Any]:
    evidence = evidence_from_policy_row(row)
    gates = evaluate_statistical_gates(evidence, rule.gate_thresholds)
    if evidence["generation_error_count"] > 0:
        gates = invalidate_generation_errors(gates, evidence["generation_error_count"])
    if (
        "robustness_rate" in rule.gate_thresholds
        and evidence["robustness_attack_error_count"] > 0
    ):
        gates = invalidate_attack_errors(
            gates, evidence["robustness_attack_error_count"]
        )
    return {"evidence": evidence, "gate_result": gates}


def invalidate_generation_errors(
    gate_result: Dict[str, Any], error_count: int
) -> Dict[str, Any]:
    """Reject incomplete screens instead of silently dropping failed generations."""
    return invalidate_execution_errors(
        gate_result,
        name="generation_execution_validity",
        error_count=error_count,
        reason="generation_execution_error",
    )


def invalidate_attack_errors(gate_result: Dict[str, Any], error_count: int) -> Dict[str, Any]:
    """Reject robustness evidence when any requested attack failed to execute."""
    return invalidate_execution_errors(
        gate_result,
        name="attack_execution_validity",
        error_count=error_count,
        reason="attack_execution_error",
    )


def invalidate_execution_errors(
    gate_result: Dict[str, Any], name: str, error_count: int, reason: str
) -> Dict[str, Any]:
    output = dict(gate_result)
    decisions = dict(output.get("decisions") or {})
    decisions[name] = {
        "value": int(error_count),
        "threshold": 0,
        "comparator": "<=",
        "passed": False,
        "reason": reason,
    }
    output["decisions"] = decisions
    output["failed_gates"] = sorted(
        set(output.get("failed_gates") or []) | {name}
    )
    output["passed"] = False
    return output


def passing_configurations(
    rows: Iterable[Dict[str, Any]],
    rule: CompiledRule,
    registry: AlgorithmRegistry,
    context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        if row.get("slice") != "rule" or row.get("rule_id") != rule.rule_id:
            continue
        algorithm = row["algorithm"]
        parameters = registry.get(algorithm).validate_parameters(row.get("psi") or {})
        evaluated = evaluate_policy_row(row, rule)
        if not evaluated["gate_result"]["passed"]:
            continue
        output.append(
            {
                "algorithm": algorithm,
                "parameters": parameters,
                "detector_binding": {
                    **registry.get(algorithm).detector_binding(parameters, context),
                    "empirical": row.get("detector", {}),
                },
                "evidence": evaluated["evidence"],
                "gate_result": evaluated["gate_result"],
                "source_variant_id": row.get("variant_id"),
            }
        )
    return output


def certificate_from_rows(
    rule: CompiledRule,
    rows: List[Dict[str, Any]],
    registry: AlgorithmRegistry,
    context: Dict[str, Any],
    valid_for: Dict[str, Any],
    final: bool = False,
) -> Optional[Dict[str, Any]]:
    if rule.watermark_decision == "do_not_watermark":
        return issue_no_watermark_certificate(rule, valid_for)
    passing = passing_configurations(rows, rule, registry, context)
    if passing:
        analyses = [
            registry.get(item["algorithm"]).analyze(item["parameters"], context)
            for item in passing
        ]
        return issue_certificate(
            rule=rule,
            configurations=passing,
            theoretical_analysis={
                "status": "theory_checked_empirically_certified",
                "analyses": analyses,
            },
            valid_for=valid_for,
            metadata={"evidence_row_count": len(rows), "rule_index": rule.rule_index},
        )
    if not final:
        return None
    attempts = []
    for row in rows:
        if row.get("slice") == "rule" and row.get("rule_id") == rule.rule_id:
            evaluated = evaluate_policy_row(row, rule)
            attempts.append(
                {
                    "algorithm": row.get("algorithm"),
                    "parameters": row.get("psi", {}),
                    **evaluated,
                }
            )
    return issue_infeasible_certificate(
        rule=rule,
        attempts=attempts,
        reason="No evaluated configuration passed every active rule gate.",
        valid_for=valid_for,
    )


def certificates_from_rows(
    constitution: CompiledConstitution,
    rows: List[Dict[str, Any]],
    registry: AlgorithmRegistry,
    context: Dict[str, Any],
    valid_for: Dict[str, Any],
    final: bool = False,
) -> Dict[str, Optional[Dict[str, Any]]]:
    return {
        rule.rule_id: certificate_from_rows(
            rule=rule,
            rows=rows,
            registry=registry,
            context=context,
            valid_for=valid_for,
            final=final,
        )
        for rule in constitution.rules
    }


def count_from_rate(rate, trials: int) -> int:
    if rate is None or trials <= 0:
        return 0
    return int(round(float(rate) * trials))
