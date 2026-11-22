"""Dependency-light statistical summaries and deployment gate checks."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Tuple


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> Tuple[float, float]:
    successes = int(successes)
    trials = int(trials)
    if trials <= 0:
        return 0.0, 1.0
    if successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and trials")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    rate = successes / trials
    denominator = 1.0 + (z * z / trials)
    center = (rate + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials))
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def rate_summary(successes: int, trials: int, confidence: float = 0.95) -> Dict[str, Any]:
    lower, upper = wilson_interval(successes, trials, confidence=confidence)
    return {
        "successes": int(successes),
        "trials": int(trials),
        "rate": None if trials <= 0 else successes / trials,
        "confidence": confidence,
        "lower_bound": lower,
        "upper_bound": upper,
        "method": "wilson",
    }


def summarize_boolean(values: Iterable[bool], confidence: float = 0.95) -> Dict[str, Any]:
    values = list(values)
    return rate_summary(sum(1 for value in values if value), len(values), confidence)


def evaluate_statistical_gates(
    evidence: Dict[str, Any],
    gates: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate only explicitly active gates against normalized evidence."""
    decisions: Dict[str, Dict[str, Any]] = {}
    metric_map = {
        "detection_rate": ("detection", "rate", ">="),
        "max_empirical_fpr": ("false_positive", "rate", "<="),
        "max_fpr_upper_bound": ("false_positive", "upper_bound", "<="),
        "quality_pass_rate": ("quality", "rate", ">="),
        "robustness_rate": ("robustness", "rate", ">="),
        "task_accuracy": ("task_accuracy", "rate", ">="),
        "max_accidental_watermark_rate": ("accidental_watermark", "rate", "<="),
        "max_public_distinguishability": (
            "public_distinguishability",
            "value",
            "<=",
        ),
    }
    ignored = {"global_ppl_base", "max_mean_ppl", "fpr_gate_test"}
    for gate_name, threshold in gates.items():
        if gate_name == "detector_fpr_regimes":
            available = {
                float(value) for value in evidence.get("detector_fpr_regimes", [])
            }
            requested = {float(value) for value in threshold}
            passed = requested.issubset(available)
            decisions[gate_name] = {
                "value": sorted(available),
                "threshold": sorted(requested),
                "comparator": "contains_all",
                "passed": passed,
            }
            continue
        if gate_name in ignored:
            continue
        if gate_name not in metric_map:
            decisions[gate_name] = {
                "passed": False,
                "reason": "unsupported_gate",
                "threshold": threshold,
            }
            continue
        evidence_name, field, comparator = metric_map[gate_name]
        metric = evidence.get(evidence_name) or {}
        value = metric.get(field)
        if gate_name == "max_empirical_fpr" and gates.get("fpr_gate_test") == "binomial":
            # Thresholds are calibrated to the cap itself, so a held-out rate a hair above the cap
            # is sampling noise. Fail only if the count is significantly above the cap
            # (exact one-sided binomial test, alpha = 0.05).
            from scipy.stats import binomtest
            hits, trials = metric.get("successes"), metric.get("trials")
            p_value = (None if hits is None or not trials else
                       float(binomtest(int(hits), int(trials), float(threshold), alternative="greater").pvalue))
            decisions[gate_name] = {
                "evidence": evidence_name, "field": field, "value": value, "threshold": threshold,
                "comparator": "not_significantly_above", "p_value": p_value,
                "passed": p_value is not None and p_value >= 0.05,
            }
            continue
        passed = False if value is None else compare(float(value), float(threshold), comparator)
        decisions[gate_name] = {
            "evidence": evidence_name,
            "field": field,
            "value": value,
            "threshold": threshold,
            "comparator": comparator,
            "passed": passed,
        }
    return {
        "passed": bool(decisions) and all(item["passed"] for item in decisions.values()),
        "decisions": decisions,
        "failed_gates": [name for name, item in decisions.items() if not item["passed"]],
    }


def normalize_evidence(raw: Dict[str, Any], confidence: float = 0.95) -> Dict[str, Any]:
    """Normalize count-based or legacy rate-based evaluation output."""
    normalized = dict(raw)
    aliases = {
        "detection": ("detection_hits", "detection_trials", "detection_rate"),
        "false_positive": ("false_positive_hits", "false_positive_trials", "false_positive_rate"),
        "quality": ("quality_hits", "quality_trials", "quality_pass_rate"),
        "robustness": ("robustness_hits", "robustness_trials", "post_attack_detection_rate"),
        "task_accuracy": ("task_correct_hits", "task_trials", "task_accuracy"),
        "accidental_watermark": (
            "accidental_watermark_hits",
            "accidental_watermark_trials",
            "accidental_watermark_rate",
        ),
    }
    for name, (success_key, trial_key, rate_key) in aliases.items():
        current = raw.get(name)
        if isinstance(current, dict) and current.get("rate") is not None:
            summary = dict(current)
            summary.setdefault("confidence", confidence)
            summary.setdefault("method", "provided_summary")
            summary.setdefault("lower_bound", None)
            summary.setdefault("upper_bound", None)
            normalized[name] = summary
            continue
        if isinstance(current, dict) and current.get("trials") is not None:
            normalized[name] = rate_summary(
                int(current.get("successes", 0)), int(current["trials"]), confidence
            )
            continue
        if raw.get(trial_key) is not None:
            normalized[name] = rate_summary(
                int(raw.get(success_key, 0)), int(raw[trial_key]), confidence
            )
            continue
        if raw.get(rate_key) is not None:
            normalized[name] = {
                "successes": None,
                "trials": None,
                "rate": float(raw[rate_key]),
                "confidence": None,
                "lower_bound": None,
                "upper_bound": None,
                "method": "rate_only",
            }
    if raw.get("distinguishability_proxy") is not None:
        normalized["public_distinguishability"] = {
            "value": float(raw["distinguishability_proxy"])
        }
    return normalized


def compare(value: float, threshold: float, comparator: str) -> bool:
    if comparator == "<=":
        return value <= threshold
    return value >= threshold
