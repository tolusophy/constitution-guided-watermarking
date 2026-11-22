import json
import os
import tempfile
import unittest

from watermark_constitution.agents import CallableJsonAgent
from watermark_constitution.artifacts import stable_hash
from watermark_constitution.constitution import compile_constitution
from watermark_constitution.constitution.schema import ProviderConstitution
from watermark_constitution.predeployment import (
    amend_workflow_gates,
    build_test_plan,
    finalize_workflow,
    initialize_workflow,
    propose_iteration,
    review_reference_results,
)


class SourceGroundedPredeploymentTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = self.temporary.name
        os.makedirs(os.path.join(self.root, "watermark"))
        os.makedirs(os.path.join(self.root, "config"))
        os.makedirs(os.path.join(self.root, "data"))
        self._write(
            "watermark/kgw.py",
            "gamma = config['gamma']\ndelta = config['delta']\nscores[green] += delta\n",
        )
        self._write("config/KGW.json", json.dumps({"gamma": 0.5, "delta": 2}))
        self._write("data/reference.jsonl", '{"prompt":"reference one"}\n')
        self._write("data/test.jsonl", '{"prompt":"held out one"}\n')
        provider = ProviderConstitution.from_dict(
            {
                "watermarks": ["KGW"],
                "rules": [
                    {
                        "id": "robust",
                        "text": "Watermark misuse prompts and prioritize robustness over quality.",
                    },
                    {"id": "general", "text": "Watermark all other responses."},
                    {"id": "editing", "text": "Do not watermark low-risk editing."},
                ],
                "gates": {
                    "detection_rate": 1.0,
                    "quality_pass_rate": 0.95,
                    "robustness_rate": 0.5,
                },
            }
        )
        self.constitution = compile_constitution(provider)
        self.protocol = {
            "max_iterations": 1,
            "algorithms": [
                {
                    "name": "KGW",
                    "source_paths": ["watermark/kgw.py"],
                    "config_paths": ["config/KGW.json"],
                }
            ],
            "parameter_spaces": {
                "KGW": {
                    "delta": {"type": "integer", "minimum": 1},
                    "gamma": {
                        "type": "float",
                        "exclusive_minimum": 0.0,
                        "exclusive_maximum": 1.0,
                    },
                    "prefix_length": {"type": "integer", "minimum": 1},
                }
            },
            "datasets": {
                "reference": {"role": "reference", "path": "data/reference.jsonl"},
                "test": {"role": "test", "path": "data/test.jsonl"},
            },
            "fixed_baselines": [
                {
                    "name": "fixed",
                    "algorithm": "KGW",
                    "parameters": {"delta": 2, "gamma": 0.5, "prefix_length": 1},
                }
            ],
        }

    def tearDown(self):
        self.temporary.cleanup()

    def test_full_workflow_freezes_passes_and_labels_best_effort(self):
        state = initialize_workflow(self.root, self.constitution, self.protocol)
        captured = {}

        def propose(_system, payload):
            captured.update(payload)
            return {
                "algorithm_analysis": [self._analysis()],
                "rule_proposals": [
                    self._proposal("robust", 5, [
                        "detection_rate", "robustness_rate", "quality_pass_rate"
                    ]),
                    self._proposal("general", 2, [
                        "detection_rate", "quality_pass_rate"
                    ]),
                ],
            }

        state = propose_iteration(state, CallableJsonAgent(propose))
        proposal = state["pending_proposal"]
        self.assertIn("numbered_content", str(captured["watermark_source"]))
        self.assertNotIn("test.jsonl", str(captured))
        self.assertNotIn("theory_registry", str(captured))

        by_rule = {item["rule_id"]: item for item in proposal["rule_proposals"]}
        summary = {
            "status": "SCREENING_COMPLETE",
            "manifest": {
                "inputs": {
                    "theory_proposal_hash": stable_hash(proposal),
                    "workflow_id": state["workflow_id"],
                    "dataset_role": "reference",
                    "dataset_hash": state["datasets"]["reference"]["sha256"],
                }
            },
            "gate_rows": [
                self._row(by_rule["robust"], passed=False, failed=["robustness_rate"]),
                self._row(by_rule["general"], passed=True, failed=[]),
            ],
        }
        review_agent = CallableJsonAgent(
            lambda _system, _payload: {
                "rule_reviews": [
                    {
                        "rule_id": "robust",
                        "incumbent_candidate_id": by_rule["robust"]["candidate_id"],
                        "assessment": "Best measured robustness-first attempt so far.",
                        "failed_gate_analysis": {
                            "robustness_rate": "The reference attack rate remains below its gate."
                        },
                        "next_iteration_guidance": "Increase the source-level green-token bias.",
                        "source_citations": self._citations(),
                    }
                ]
            }
        )
        state = review_reference_results(state, summary, review_agent)
        self.assertEqual(state["rules"]["general"]["status"], "VALIDATED")
        self.assertEqual(state["rules"]["robust"]["status"], "PENDING")
        self.assertEqual(state["status"], "READY_TO_FINALIZE")

        policy = finalize_workflow(state)
        policies = {item["rule_id"]: item for item in policy["rule_policies"]}
        self.assertEqual(policies["general"]["validation_status"], "VALIDATED")
        self.assertEqual(policies["robust"]["validation_status"], "BEST_EFFORT")
        self.assertTrue(policies["robust"]["provider_approval_required"])
        plan = build_test_plan(policy)
        self.assertEqual(plan["dataset_role"], "test")
        self.assertEqual(
            {arm["policy_type"] for arm in plan["policy_arms"]},
            {"constitutional", "fixed_baseline"},
        )

    def test_illegal_agent_configuration_is_rejected(self):
        state = initialize_workflow(self.root, self.constitution, self.protocol)

        def propose(_system, _payload):
            robust = self._proposal(
                "robust", 2.5,
                ["detection_rate", "robustness_rate", "quality_pass_rate"],
            )
            return {
                "algorithm_analysis": [self._analysis()],
                "rule_proposals": [
                    robust,
                    self._proposal("general", 2, ["detection_rate", "quality_pass_rate"]),
                ],
            }

        with self.assertRaisesRegex(ValueError, "must be an integer"):
            propose_iteration(state, CallableJsonAgent(propose))

    def test_removed_gate_reuses_stored_evidence_and_retains_confidence_interval(self):
        old_provider = ProviderConstitution.from_dict(
            {
                **self.constitution.provider.to_dict(),
                "gates": {
                    **self.constitution.provider.gates,
                    "max_fpr_upper_bound": 0.01,
                },
            }
        )
        state = initialize_workflow(
            self.root, compile_constitution(old_provider), self.protocol
        )
        priorities = {
            "robust": [
                "detection_rate",
                "robustness_rate",
                "quality_pass_rate",
                "max_fpr_upper_bound",
            ],
            "general": [
                "detection_rate",
                "quality_pass_rate",
                "max_fpr_upper_bound",
            ],
        }
        state = propose_iteration(
            state,
            CallableJsonAgent(
                lambda _system, _payload: {
                    "algorithm_analysis": [self._analysis()],
                    "rule_proposals": [
                        self._proposal("robust", 5, priorities["robust"]),
                        self._proposal("general", 2, priorities["general"]),
                    ],
                }
            ),
        )
        proposal = state["pending_proposal"]
        rows = []
        for item in proposal["rule_proposals"]:
            row = self._row(item, passed=True, failed=[])
            row["evidence"] = {
                "detection": {"rate": 1.0},
                "quality": {"rate": 1.0},
                "robustness": {"rate": 0.6},
                "false_positive": {"rate": 0.01, "upper_bound": 0.02},
                "generation_error_count": 0,
                "robustness_attack_error_count": 0,
            }
            row["gate_result"]["passed"] = False
            row["gate_result"]["failed_gates"] = ["max_fpr_upper_bound"]
            row["gate_result"]["decisions"]["max_fpr_upper_bound"] = {
                "passed": False,
                "value": 0.02,
                "threshold": 0.01,
            }
            rows.append(row)
        summary = {
            "status": "SCREENING_COMPLETE",
            "manifest": {
                "inputs": {
                    "theory_proposal_hash": stable_hash(proposal),
                    "workflow_id": state["workflow_id"],
                    "dataset_role": "reference",
                    "dataset_hash": state["datasets"]["reference"]["sha256"],
                }
            },
            "gate_rows": rows,
            "passing_pairs": [],
        }

        amended_state, amended_summary = amend_workflow_gates(
            self.root, state, summary, self.constitution
        )

        self.assertEqual(len(amended_summary["passing_pairs"]), 2)
        self.assertNotIn(
            "max_fpr_upper_bound",
            amended_state["rules"]["general"]["rule"]["active_gates"],
        )
        self.assertEqual(
            amended_summary["gate_rows"][0]["evidence"]["false_positive"]["upper_bound"],
            0.02,
        )
        self.assertNotEqual(amended_state["workflow_id"], state["workflow_id"])

    def test_reference_overlaps_become_recurrence_ranked_rule_contracts(self):
        self._write(
            "data/reference.jsonl",
            json.dumps(
                {
                    "prompt": "overlap",
                    "applicable_rule_ids": ["robust", "quality"],
                }
            )
            + "\n",
        )
        provider = ProviderConstitution.from_dict(
            {
                "watermarks": ["KGW"],
                "rules": [
                    {
                        "id": "robust",
                        "text": (
                            "Watermark misuse prompts and prioritize robustness over quality."
                        ),
                    },
                    {
                        "id": "quality",
                        "text": (
                            "Watermark factual prompts and prioritize quality and detectability."
                        ),
                    },
                    {"id": "general", "text": "Watermark all other responses."},
                    {"id": "editing", "text": "Do not watermark low-risk editing."},
                ],
                "gates": {
                    "detection_rate": 1.0,
                    "quality_pass_rate": 0.95,
                    "robustness_rate": 0.5,
                },
            }
        )
        state = initialize_workflow(
            self.root, compile_constitution(provider), self.protocol
        )
        profile = state["rules"]["profile__quality__robust"]["rule"]
        self.assertEqual(profile["profile_kind"], "overlap")
        self.assertEqual(profile["objective_counts"]["quality"], 2)
        self.assertEqual(profile["objective_priority"][0], "quality")
        self.assertIn("robustness_rate", profile["active_gates"])
        self.assertEqual(profile["reference_prompt_count"], 1)
        self.assertEqual(
            state["reference_profile_map"]["profile__quality__robust"],
            "profile__quality__robust",
        )

    def test_test_results_cannot_enter_reference_review(self):
        state = initialize_workflow(self.root, self.constitution, self.protocol)
        state = propose_iteration(
            state,
            CallableJsonAgent(
                lambda _system, _payload: {
                    "algorithm_analysis": [self._analysis()],
                    "rule_proposals": [
                        self._proposal(
                            "robust", 5,
                            ["detection_rate", "robustness_rate", "quality_pass_rate"],
                        ),
                        self._proposal(
                            "general", 2, ["detection_rate", "quality_pass_rate"]
                        ),
                    ],
                }
            ),
        )
        proposal = state["pending_proposal"]
        summary = {
            "status": "SCREENING_COMPLETE",
            "manifest": {
                "inputs": {
                    "theory_proposal_hash": stable_hash(proposal),
                    "workflow_id": state["workflow_id"],
                    "dataset_role": "test",
                    "dataset_hash": state["datasets"]["test"]["sha256"],
                }
            },
            "gate_rows": [],
        }
        with self.assertRaisesRegex(ValueError, "reference dataset"):
            review_reference_results(state, summary, CallableJsonAgent(lambda *_: {}))

    def _analysis(self):
        return {
            "algorithm": "KGW",
            "mechanics": ["The implementation biases green-token scores."],
            "parameter_effects": {
                "delta": "Controls the added bias.",
                "gamma": "Controls the green-list proportion.",
                "prefix_length": "Controls context used by the seeding function.",
            },
            "detector_dependencies": ["Detection depends on gamma and prefix_length."],
            "theoretical_claims": ["Delta is added to green-token logits."],
            "limitations": ["Robustness requires empirical validation."],
            "source_citations": self._citations(),
        }

    def _proposal(self, rule_id, delta, priorities):
        return {
            "rule_id": rule_id,
            "algorithm": "KGW",
            "parameters": {"delta": delta, "gamma": 0.5, "prefix_length": 1},
            "gate_priority": priorities,
            "reasoning": "The source shows that delta directly changes the green-token bias.",
            "parameter_reasoning": {
                "delta": "Chosen for the rule-specific bias tradeoff.",
                "gamma": "Keeps a balanced green-list fraction.",
                "prefix_length": "Uses the shortest legal context.",
            },
            "expected_tradeoffs": {
                name: "Requires reference validation."
                for name in priorities
            },
            "theoretical_assessment": {
                "claims": ["The chosen delta changes the implemented generation bias."],
                "assumptions": ["Generation and detection use matching configuration."],
                "unknowns_requiring_reference_validation": [
                    "Detection, quality, and attack rates on provider-model outputs."
                ],
            },
            "source_citations": self._citations(),
        }

    def _citations(self):
        return [
            {
                "path": "watermark/kgw.py",
                "start_line": 1,
                "end_line": 3,
                "claim": "The implementation reads gamma and delta and applies the bias.",
            }
        ]

    def _row(self, proposal, passed, failed):
        decisions = {
            "detection_rate": {"passed": True, "value": 1.0, "threshold": 1.0},
            "quality_pass_rate": {"passed": True, "value": 1.0, "threshold": 0.95},
        }
        if proposal["rule_id"] == "robust":
            decisions["robustness_rate"] = {
                "passed": passed,
                "value": 0.4 if not passed else 0.6,
                "threshold": 0.5,
            }
        return {
            "rule_id": proposal["rule_id"],
            "candidate_id": proposal["candidate_id"],
            "algorithm": proposal["algorithm"],
            "parameters": proposal["parameters"],
            "evidence": {"mean_ppl": 5.0},
            "gate_result": {
                "passed": passed,
                "failed_gates": failed,
                "decisions": decisions,
            },
        }

    def _write(self, relative, content):
        with open(os.path.join(self.root, relative), "w", encoding="utf-8") as handle:
            handle.write(content)


if __name__ == "__main__":
    unittest.main()
