"""Legal, adaptive candidate generation for watermark certification."""

from __future__ import annotations

import itertools
from typing import Any, Dict, Iterable, List, Sequence

from watermark_constitution.artifacts import stable_hash
from watermark_constitution.certification.registry import AlgorithmSpec


class CandidatePlanner:
    """Theory-aware deterministic fallback for an LLM verification agent."""

    def __init__(self, spec: AlgorithmSpec, parameter_space: Dict[str, Any]):
        self.spec = spec
        self.parameter_space = parameter_space

    def initial_candidates(self) -> List[Dict[str, Any]]:
        if self.spec.name != "KGW":
            return materialize_parameter_space(self.parameter_space)
        delta_domain = integer_anchors(self.parameter_space.get("delta", {}))
        gamma_domain = numeric_anchors(self.parameter_space.get("gamma", {}), default=[0.25, 0.5])
        prefix_domain = integer_anchors(
            self.parameter_space.get("prefix_length", {"min": 1, "max": 1})
        )
        return unique_candidates(
            {
                "delta": delta,
                "gamma": gamma,
                "prefix_length": prefix,
            }
            for delta, gamma, prefix in itertools.product(delta_domain, gamma_domain, prefix_domain)
        )

    def revise(
        self,
        evaluated: Sequence[Dict[str, Any]],
        failed_gates: Sequence[str],
    ) -> List[Dict[str, Any]]:
        if self.spec.name != "KGW" or not evaluated:
            return []
        best = min(
            evaluated,
            key=lambda item: (len(item.get("gate_result", {}).get("failed_gates", [])), -int(item["parameters"]["delta"])),
        )
        parameters = dict(best["parameters"])
        delta_spec = self.parameter_space.get("delta", {})
        minimum = int(delta_spec.get("min", delta_spec.get("minimum", 1)))
        maximum = int(delta_spec.get("max", delta_spec.get("maximum", max(minimum, 10))))
        direction = 0
        if any(name in failed_gates for name in ("detection_rate", "robustness_rate")):
            direction = 1
        if any(name in failed_gates for name in ("quality_pass_rate", "task_accuracy")):
            direction = -1 if direction == 0 else direction
        proposed = []
        for step in (1, 2):
            delta = parameters["delta"] + direction * step
            if minimum <= delta <= maximum:
                proposed.append({**parameters, "delta": delta})
        return unique_candidates(proposed)


def materialize_parameter_space(space: Dict[str, Any]) -> List[Dict[str, Any]]:
    names = sorted(space)
    domains = []
    for name in names:
        spec = space[name]
        if isinstance(spec, list):
            values = spec
        elif str(spec.get("type", "float")) == "integer":
            values = integer_anchors(spec)
        else:
            values = numeric_anchors(spec)
        domains.append(values)
    return [dict(zip(names, values)) for values in itertools.product(*domains)]


def integer_anchors(spec: Dict[str, Any]) -> List[int]:
    minimum = int(spec.get("min", spec.get("minimum", 1)))
    maximum = int(spec.get("max", spec.get("maximum", minimum)))
    if maximum < minimum:
        raise ValueError("Integer parameter maximum must be at least its minimum")
    default = spec.get("default")
    midpoint = (minimum + maximum) // 2
    values = [minimum, midpoint, maximum]
    if default is not None:
        values.append(int(default))
    return sorted({value for value in values if minimum <= value <= maximum})


def numeric_anchors(spec: Dict[str, Any], default=None) -> List[float]:
    if isinstance(spec, list):
        return [float(value) for value in spec]
    minimum = spec.get("min", spec.get("minimum"))
    maximum = spec.get("max", spec.get("maximum"))
    if minimum is None or maximum is None:
        return list(default or [0.25])
    minimum = float(minimum)
    maximum = float(maximum)
    if maximum < minimum:
        raise ValueError("Numeric parameter maximum must be at least its minimum")
    midpoint = (minimum + maximum) / 2.0
    values = [minimum, midpoint, maximum]
    if spec.get("default") is not None:
        values.append(float(spec["default"]))
    return sorted(set(values))


def unique_candidates(candidates: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    seen = set()
    for candidate in candidates:
        identifier = stable_hash(candidate)
        if identifier not in seen:
            output.append(dict(candidate))
            seen.add(identifier)
    return output
