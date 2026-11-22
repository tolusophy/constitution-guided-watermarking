"""Watermark algorithm registry for legal domains and theoretical analyzers."""

from __future__ import annotations

from typing import Any, Dict, Iterable


class AlgorithmSpec:
    name = "unknown"

    def parameter_schema(self) -> Dict[str, Dict[str, Any]]:
        raise NotImplementedError

    def validate_parameters(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def analyze(self, parameters: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def detector_binding(self, parameters: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def theory_reference(self) -> Dict[str, Any]:
        return {
            "algorithm": self.name,
            "status": "No deterministic theory reference is registered.",
        }


class AlgorithmRegistry:
    def __init__(self):
        self._specs: Dict[str, AlgorithmSpec] = {}

    def register(self, spec: AlgorithmSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> AlgorithmSpec:
        if name not in self._specs:
            raise KeyError(f"No theoretical registry entry for watermark algorithm {name}")
        return self._specs[name]

    def names(self):
        return sorted(self._specs)


def default_registry() -> AlgorithmRegistry:
    from watermark_constitution.certification.algorithms.kgw import KGWSpec

    registry = AlgorithmRegistry()
    registry.register(KGWSpec())
    return registry
