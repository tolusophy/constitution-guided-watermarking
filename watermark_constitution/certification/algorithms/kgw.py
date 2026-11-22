"""Conservative theoretical bookkeeping for KGW-style watermarks."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Dict

from watermark_constitution.certification.registry import AlgorithmSpec


class KGWSpec(AlgorithmSpec):
    name = "KGW"

    def parameter_schema(self) -> Dict[str, Dict[str, Any]]:
        return {
            "delta": {"type": "integer", "minimum": 1},
            "gamma": {"type": "float", "exclusive_minimum": 0.0, "exclusive_maximum": 1.0},
            "prefix_length": {"type": "integer", "minimum": 1},
        }

    def validate_parameters(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        unknown = set(parameters) - {"delta", "gamma", "prefix_length"}
        if unknown:
            raise ValueError(f"Unsupported KGW parameters: {sorted(unknown)}")
        required = {"delta", "gamma"}
        missing = required - set(parameters)
        if missing:
            raise ValueError(f"Missing KGW parameters: {sorted(missing)}")
        delta = parameters["delta"]
        if isinstance(delta, bool) or int(delta) != float(delta) or int(delta) < 1:
            raise ValueError("KGW delta must be a positive integer")
        gamma = float(parameters["gamma"])
        if not 0.0 < gamma < 1.0:
            raise ValueError("KGW gamma must be in (0, 1)")
        prefix_length = parameters.get("prefix_length", 1)
        if isinstance(prefix_length, bool) or int(prefix_length) != float(prefix_length):
            raise ValueError("KGW prefix_length must be an integer")
        if int(prefix_length) < 1:
            raise ValueError("KGW prefix_length must be positive")
        return {
            "delta": int(delta),
            "gamma": gamma,
            "prefix_length": int(prefix_length),
        }

    def theory_reference(self) -> Dict[str, Any]:
        return {
            "algorithm": self.name,
            "detector_statistic": (
                "z=(G-gamma*T)/sqrt(T*gamma*(1-gamma)), where G is the "
                "green-token count in a visible answer of T scored tokens"
            ),
            "null_model": (
                "G is approximately Binomial(T, gamma) for unwatermarked text "
                "under the independent-token approximation"
            ),
            "strict_threshold": "z >= Phi^{-1}(1-alpha) for target FPR alpha",
            "parameter_roles": {
                "delta": "integer generation logit bias; detector invariant",
                "gamma": "green-list fraction shared by generation and detector",
                "prefix_length": "context width shared by generation and detector",
            },
            "certifiable_claims": [
                "Legal parameter-domain membership",
                "Null-threshold arithmetic under stated assumptions",
                "Exact generation-detector parameter dependencies",
            ],
            "empirical_only_claims": [
                "Watermarked detection rate",
                "Perplexity or task quality",
                "Paraphrase robustness",
            ],
            "warning": (
                "Increasing delta is a directional hypothesis for detectability "
                "and robustness, not a universal theorem for model outputs."
            ),
        }

    def analyze(self, parameters: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        parameters = self.validate_parameters(parameters)
        answer_tokens = int(context.get("answer_tokens") or context.get("minimum_answer_tokens") or 200)
        fpr_regimes = context.get("detector_fpr_regimes") or [0.01]
        thresholds = []
        for alpha in fpr_regimes:
            alpha = float(alpha)
            if not 0.0 < alpha < 1.0:
                raise ValueError("KGW detector FPR regimes must be in (0, 1)")
            z_threshold = NormalDist().inv_cdf(1.0 - alpha)
            minimum_green_tokens = math.ceil(
                parameters["gamma"] * answer_tokens
                + z_threshold
                * math.sqrt(
                    answer_tokens
                    * parameters["gamma"]
                    * (1.0 - parameters["gamma"])
                )
            )
            thresholds.append(
                {
                    "target_fpr": alpha,
                    "z_threshold": z_threshold,
                    "answer_tokens": answer_tokens,
                    "minimum_green_tokens": minimum_green_tokens,
                }
            )

        forgery = theoretical_forgery_status(context)
        return {
            "algorithm": self.name,
            "parameters": parameters,
            "null_model": "G ~ Binomial(T, gamma) under the independent-token approximation",
            "detector_thresholds": thresholds,
            "directional_claims": {
                "delta": {
                    "detectability": "nondecreasing hypothesis",
                    "quality": "nonincreasing hypothesis",
                    "robustness": "nondecreasing hypothesis",
                },
                "gamma": "No universal quality/robustness monotonicity is certified.",
            },
            "assumptions": [
                "The tokenizer and green-list construction match generation and detection.",
                "The visible answer length satisfies the certificate length bin.",
                "The binomial null is an approximation and does not certify watermarked TPR.",
                "Empirical testing is required for detectability, quality, and robustness gates.",
            ],
            "forgery": forgery,
            "status": "theory_checked_empirical_verification_required",
        }

    def detector_binding(self, parameters: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        parameters = self.validate_parameters(parameters)
        return {
            "algorithm": self.name,
            "key_policy_id": context.get("key_policy_id", "provider-default"),
            "gamma": parameters["gamma"],
            "prefix_length": parameters["prefix_length"],
            "generation_delta": parameters["delta"],
            "detector_implementation_hash": context.get("detector_implementation_hash"),
        }


def theoretical_forgery_status(context: Dict[str, Any]) -> Dict[str, Any]:
    policy = context.get("forgery_policy") or {}
    assumptions = {
        "randomized_selection": bool(policy.get("randomized_selection")),
        "secret_keys": bool(policy.get("secret_keys")),
        "instantiation_count": int(policy.get("instantiation_count", 1)),
        "threat_model": policy.get("threat_model"),
    }
    certified = (
        assumptions["randomized_selection"]
        and assumptions["secret_keys"]
        and assumptions["instantiation_count"] > 1
        and bool(assumptions["threat_model"])
    )
    return {
        "status": "assumptions_satisfied" if certified else "not_certified",
        "assumptions": assumptions,
        "note": "No wrong-key empirical proxy is used.",
    }
