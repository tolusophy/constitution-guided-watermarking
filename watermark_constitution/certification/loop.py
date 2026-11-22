"""Iterative theory-plus-empirical watermark certification."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from watermark_constitution.agents import JsonAgent
from watermark_constitution.artifacts import stable_hash
from watermark_constitution.certification.certificate import (
    issue_certificate,
    issue_infeasible_certificate,
    issue_no_watermark_certificate,
)
from watermark_constitution.certification.registry import AlgorithmRegistry
from watermark_constitution.certification.search import CandidatePlanner, unique_candidates
from watermark_constitution.certification.statistics import (
    evaluate_statistical_gates,
    normalize_evidence,
)
from watermark_constitution.constitution.schema import CompiledRule


Evaluator = Callable[[CompiledRule, str, Dict[str, Any]], Dict[str, Any]]


class CertificationLoop:
    def __init__(
        self,
        registry: AlgorithmRegistry,
        evaluator: Evaluator,
        verification_agent: Optional[JsonAgent] = None,
        max_iterations: int = 8,
        target_configuration_count: int = 1,
        confidence: float = 0.95,
    ):
        self.registry = registry
        self.evaluator = evaluator
        self.verification_agent = verification_agent
        self.max_iterations = int(max_iterations)
        self.target_configuration_count = int(target_configuration_count)
        self.confidence = float(confidence)

    def certify(
        self,
        rule: CompiledRule,
        algorithms: List[str],
        parameter_spaces: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
        valid_for: Dict[str, Any],
    ) -> Dict[str, Any]:
        if rule.watermark_decision == "do_not_watermark":
            return issue_no_watermark_certificate(rule, valid_for)

        attempts: List[Dict[str, Any]] = []
        passing: List[Dict[str, Any]] = []
        seen = set()
        candidates = self._initial_candidates(rule, algorithms, parameter_spaces, context)

        for iteration in range(self.max_iterations):
            iteration_attempts = []
            for candidate in candidates:
                algorithm = candidate["algorithm"]
                spec = self.registry.get(algorithm)
                parameters = spec.validate_parameters(candidate["parameters"])
                candidate_id = stable_hash({"algorithm": algorithm, "parameters": parameters})
                if candidate_id in seen:
                    continue
                seen.add(candidate_id)
                theory = spec.analyze(parameters, context)
                detector_binding = spec.detector_binding(parameters, context)
                raw_evidence = self.evaluator(rule, algorithm, parameters)
                evidence = normalize_evidence(raw_evidence, confidence=self.confidence)
                evidence.setdefault(
                    "detector_fpr_regimes",
                    list(context.get("detector_fpr_regimes") or []),
                )
                gate_result = evaluate_statistical_gates(evidence, rule.gate_thresholds)
                attempt = {
                    "iteration": iteration,
                    "candidate_id": candidate_id,
                    "algorithm": algorithm,
                    "parameters": parameters,
                    "theory": theory,
                    "detector_binding": detector_binding,
                    "evidence": evidence,
                    "gate_result": gate_result,
                }
                attempts.append(attempt)
                iteration_attempts.append(attempt)
                if gate_result["passed"]:
                    passing.append(
                        {
                            "algorithm": algorithm,
                            "parameters": parameters,
                            "detector_binding": detector_binding,
                            "evidence": evidence,
                            "gate_result": gate_result,
                            "theory_status": theory["status"],
                        }
                    )
            if len(passing) >= self.target_configuration_count:
                return issue_certificate(
                    rule=rule,
                    configurations=passing,
                    theoretical_analysis=summarize_theory(attempts),
                    valid_for=valid_for,
                    metadata={"iterations": iteration + 1, "attempt_count": len(attempts)},
                )
            candidates = self._revise_candidates(
                rule=rule,
                algorithms=algorithms,
                parameter_spaces=parameter_spaces,
                context=context,
                attempts=attempts,
                iteration_attempts=iteration_attempts,
            )
            if not candidates:
                break

        return issue_infeasible_certificate(
            rule=rule,
            attempts=attempts,
            reason="No legal configuration passed all active gates within the verification budget.",
            valid_for=valid_for,
        )

    def _initial_candidates(self, rule, algorithms, parameter_spaces, context):
        if self.verification_agent is not None:
            proposed = self._agent_candidates(
                phase="initial",
                rule=rule,
                algorithms=algorithms,
                parameter_spaces=parameter_spaces,
                context=context,
                attempts=[],
            )
            if proposed:
                return proposed
        candidates = []
        for algorithm in algorithms:
            planner = CandidatePlanner(self.registry.get(algorithm), parameter_spaces[algorithm])
            candidates.extend(
                {"algorithm": algorithm, "parameters": parameters}
                for parameters in planner.initial_candidates()
            )
        return unique_agent_candidates(candidates)

    def _revise_candidates(
        self,
        rule,
        algorithms,
        parameter_spaces,
        context,
        attempts,
        iteration_attempts,
    ):
        if self.verification_agent is not None:
            proposed = self._agent_candidates(
                phase="revision",
                rule=rule,
                algorithms=algorithms,
                parameter_spaces=parameter_spaces,
                context=context,
                attempts=attempts,
            )
            if proposed:
                return proposed
        candidates = []
        failed_gates = sorted(
            {
                gate
                for attempt in iteration_attempts
                for gate in attempt["gate_result"]["failed_gates"]
            }
        )
        for algorithm in algorithms:
            algorithm_attempts = [item for item in attempts if item["algorithm"] == algorithm]
            planner = CandidatePlanner(self.registry.get(algorithm), parameter_spaces[algorithm])
            candidates.extend(
                {"algorithm": algorithm, "parameters": parameters}
                for parameters in planner.revise(algorithm_attempts, failed_gates)
            )
        return unique_agent_candidates(candidates)

    def _agent_candidates(
        self,
        phase,
        rule,
        algorithms,
        parameter_spaces,
        context,
        attempts,
    ):
        response = self.verification_agent.complete(
            "You are an offline watermark verification agent. Propose legal configurations for empirical verification. Do not claim that a configuration passes before seeing measurements. Do not change provider rules or gates. Return only JSON.",
            {
                "phase": phase,
                "rule": rule.to_dict(),
                "allowed_algorithms": algorithms,
                "parameter_spaces": parameter_spaces,
                "algorithm_schemas": {
                    name: self.registry.get(name).parameter_schema() for name in algorithms
                },
                "context": context,
                "previous_attempts": compact_attempts(attempts),
                "output_schema": {
                    "candidates": [
                        {"algorithm": "allowed algorithm", "parameters": {}}
                    ],
                    "analysis": "brief reasoning summary",
                },
            },
        )
        candidates = response.get("candidates") or []
        output = []
        for candidate in candidates:
            algorithm = candidate.get("algorithm")
            if algorithm not in algorithms:
                continue
            try:
                parameters = self.registry.get(algorithm).validate_parameters(
                    candidate.get("parameters") or {}
                )
                validate_against_space(parameters, parameter_spaces[algorithm])
            except (TypeError, ValueError):
                continue
            output.append({"algorithm": algorithm, "parameters": parameters})
        return unique_agent_candidates(output)


def validate_against_space(parameters: Dict[str, Any], space: Dict[str, Dict[str, Any]]) -> None:
    for name, value in parameters.items():
        if name not in space:
            raise ValueError(f"Parameter {name} is outside the provider search space")
        spec = space[name]
        minimum = spec.get("min", spec.get("minimum"))
        maximum = spec.get("max", spec.get("maximum"))
        if minimum is not None and float(value) < float(minimum):
            raise ValueError(f"Parameter {name} is below the search space")
        if maximum is not None and float(value) > float(maximum):
            raise ValueError(f"Parameter {name} is above the search space")


def compact_attempts(attempts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "algorithm": item["algorithm"],
            "parameters": item["parameters"],
            "failed_gates": item["gate_result"]["failed_gates"],
            "evidence": item["evidence"],
        }
        for item in attempts
    ]


def summarize_theory(attempts: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "status": "theory_checked_empirically_certified",
        "analyses": [
            {
                "algorithm": item["algorithm"],
                "parameters": item["parameters"],
                "analysis": item["theory"],
            }
            for item in attempts
            if item["gate_result"]["passed"]
        ],
    }


def unique_agent_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    seen = set()
    for candidate in candidates:
        identifier = stable_hash(candidate)
        if identifier not in seen:
            output.append(candidate)
            seen.add(identifier)
    return output
