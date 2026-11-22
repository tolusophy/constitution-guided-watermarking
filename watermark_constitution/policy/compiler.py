"""Compile verified watermark policy tables into provider-facing modes."""

from typing import Dict, Iterable, List, Tuple


def compile_policy_modes(policy_rows: Iterable[Dict], modes: List[Dict]) -> Dict:
    rows = list(policy_rows)
    compiled = {}
    for mode in modes:
        mode_rows, candidate_scope = rows_for_mode(rows, mode)
        selected, candidates = select_variant_for_mode(mode_rows, mode)
        compiled[mode["name"]] = {
            "mode": mode,
            "selected": selected,
            "candidate_count": len(candidates),
            "passed_gate_count": sum(1 for row in candidates if row["_gate_passed"]),
            "candidate_scope": candidate_scope,
        }
    return {"modes": compiled}


def rows_for_mode(rows: List[Dict], mode: Dict) -> Tuple[List[Dict], str]:
    mode_name = mode.get("name")
    if mode_name:
        matching = [
            row
            for row in rows
            if row.get("slice") == "policy_mode" and row.get("policy_mode") == mode_name
        ]
        if matching:
            return matching, f"policy_mode:{mode_name}"

    overall = [row for row in rows if row.get("slice") == "overall"]
    if overall:
        return overall, "overall"
    return rows, "all_rows"


def select_variant_for_mode(rows: List[Dict], mode: Dict) -> Tuple[Dict, List[Dict]]:
    scored = []
    for row in rows:
        gate_passed, gate_decisions = evaluate_gates(row, mode.get("gates", {}))
        score, score_terms = score_row(row, mode.get("weights", {}))
        scored.append(
            {
                **row,
                "_gate_passed": gate_passed,
                "_gate_decisions": gate_decisions,
                "_mode_score": score,
                "_score_terms": score_terms,
            }
        )

    passing = [row for row in scored if row["_gate_passed"]]
    if not passing:
        return None, scored
    selected = select_from_pool(passing, mode, has_passing=True)
    selected["selection_status"] = "passed_gates"
    return selected, scored


def select_from_pool(pool: List[Dict], mode: Dict, has_passing: bool) -> Dict:
    optimization = mode.get("optimization", {})
    if has_passing and optimization:
        opt_type = optimization.get("type", optimization.get("objective"))
        if opt_type in {"minimize_parameter", "min_parameter"}:
            parameter = optimization["parameter"]
            return min(
                pool,
                key=lambda row: (
                    parameter_value(row, parameter, default=float("inf")),
                    -float(row.get("_mode_score", 0.0)),
                ),
            )
        if opt_type in {"maximize_parameter", "max_parameter"}:
            parameter = optimization["parameter"]
            return max(
                pool,
                key=lambda row: (
                    parameter_value(row, parameter, default=float("-inf")),
                    float(row.get("_mode_score", 0.0)),
                ),
            )
        if opt_type == "first_passing":
            return min(pool, key=lambda row: int(row.get("search_index", row.get("index", 10**12))))
    return max(pool, key=lambda row: row["_mode_score"])


def parameter_value(row: Dict, parameter: str, default=None):
    psi = row.get("psi") or {}
    if parameter in psi:
        return psi[parameter]
    for part in parameter.split("."):
        if isinstance(psi, dict) and part in psi:
            psi = psi[part]
        else:
            return default
    return psi


def evaluate_gates(row: Dict, gates: Dict) -> Tuple[bool, Dict]:
    decisions = {}
    checks = {
        "min_detection_rate": ("detection_rate", ">="),
        "min_quality_pass_rate": ("quality_pass_rate", ">="),
        "min_post_attack_detection_rate": ("post_attack_detection_rate", ">="),
        "min_robustness_rate": ("post_attack_detection_rate", ">="),
        "max_mean_ppl": ("mean_ppl", "<="),
        "max_distinguishability_proxy": ("distinguishability_proxy", "<="),
        "max_public_distinguishability": ("distinguishability_proxy", "<="),
        "max_empirical_fpr": ("false_positive_rate", "<="),
        "max_fpr_upper_bound": ("false_positive_upper_bound", "<="),
        "min_task_accuracy": ("task_accuracy", ">="),
    }
    for gate_name, threshold in gates.items():
        if gate_name not in checks or threshold is None:
            continue
        metric_name, comparator = checks[gate_name]
        value = row.get(metric_name)
        passed = False if value is None else compare(float(value), float(threshold), comparator)
        decisions[gate_name] = {
            "metric": metric_name,
            "value": value,
            "threshold": threshold,
            "comparator": comparator,
            "passed": passed,
        }
    return all(item["passed"] for item in decisions.values()), decisions


def score_row(row: Dict, weights: Dict) -> Tuple[float, Dict]:
    public_undetectability = public_undetectability_term(
        row.get("distinguishability_proxy")
    )
    terms = {
        "detectability": metric_or_zero(row.get("detection_rate")),
        "quality": metric_or_zero(row.get("quality_pass_rate")),
        "robustness": metric_or_zero(row.get("post_attack_detection_rate")),
        "public_undetectability": public_undetectability,
    }
    score = 0.0
    for name, value in terms.items():
        score += float(weights.get(name, 0.0)) * value
    # Preserve old experiment configs without presenting forgery as an objective.
    score += float(weights.get("forgery_resistance", 0.0)) * public_undetectability
    return score, terms


def metric_or_zero(value) -> float:
    return 0.0 if value is None else float(value)


def public_undetectability_term(distinguishability_proxy) -> float:
    if distinguishability_proxy is None:
        return 0.0
    return 1.0 - float(distinguishability_proxy)


def compare(value: float, threshold: float, comparator: str) -> bool:
    if comparator == "<=":
        return value <= threshold
    return value >= threshold
