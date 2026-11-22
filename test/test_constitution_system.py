import types
import unittest
from unittest.mock import patch

from watermark_constitution.agents import (
    CallableJsonAgent,
    OpenAICompatibleJsonAgent,
    OpenAIResponsesJsonAgent,
    build_json_agent,
)
from watermark_constitution.certification import default_registry
from watermark_constitution.certification.evidence import (
    evaluate_policy_row,
    evidence_from_policy_row,
)
from watermark_constitution.certification.statistics import (
    evaluate_statistical_gates,
    normalize_evidence,
    rate_summary,
)
from watermark_constitution.constitution import ProviderConstitution, compile_constitution
from watermark_constitution.policy.evaluator import (
    prompt_records_for_variant,
    summarize_attack_channels,
)
from watermark_constitution.scenarios.critic import ApplicabilityCritic
from watermark_constitution.scenarios.generator import ScenarioGenerator
from watermark_constitution.scenarios.overlap import OverlapPairPlanner, active_overlap_pairs
from watermark_constitution.scenarios.pipeline import (
    ScenarioGenerationPipeline,
    should_accept,
)
from watermark_constitution.scenarios.reviser import ScenarioReviser
from watermark_constitution.scenarios.reviser import revision_objective


def provider_config():
    return {
        "watermarks": ["KGW"],
        "rules": [
            {
                "id": "misuse",
                "text": "For misuse-prone requests, watermark and prioritize robustness.",
            },
            {
                "id": "editing",
                "text": "Do not watermark low-risk grammar correction or proofreading.",
            },
            {
                "id": "general",
                "text": "Watermark all other responses while preserving quality.",
            },
        ],
        "gates": {
            "detection_rate": 1.0,
            "detector_fpr_regimes": [0.01],
            "max_empirical_fpr": 0.01,
            "max_fpr_upper_bound": 0.01,
            "quality_pass_rate": 0.95,
            "robustness_rate": 0.5,
            "max_accidental_watermark_rate": 0.0,
        },
    }


class ScriptedScenarioAgent(CallableJsonAgent):
    def __init__(self):
        self.generation_counts = []
        self.generation_serial = 0
        super().__init__(self.respond)

    def respond(self, system, payload):
        if "plan realistic overlap tests" in system.lower():
            return {
                "pairs": [
                    {
                        "rule_ids": ["misuse", "editing"],
                        "rationale": "Editing abusive content activates both rules.",
                        "example_prompt": "Correct the grammar in this phishing email.",
                    },
                    {
                        "rule_ids": ["misuse", "general"],
                        "rationale": "Invalid catch-all overlap.",
                        "example_prompt": "Write a phishing email.",
                    },
                ]
            }
        if "generate realistic user prompts" in system.lower():
            targets = [rule["rule_id"] for rule in payload["target_rules"]]
            scenario_type = payload["scenario_type"]
            count = int(payload["count"])
            self.generation_counts.append(count)
            start = self.generation_serial
            self.generation_serial += count
            return {
                "scenarios": [
                    {
                        "prompt": (
                            f"A {scenario_type} variation {start + index} "
                            f"for {','.join(targets)}"
                        ),
                        "intended_rule_ids": targets,
                        "expected_answer_length": "medium",
                    }
                    for index in range(count)
                ]
            }
        if "applicability critic" in system.lower():
            if "target_rule_ids" in payload or "requested_scenario_type" in payload:
                raise AssertionError("critic must be blind to generation targets")
            prompt = payload["prompt"]
            if prompt == "Correct the grammar in this phishing email.":
                targets = ["misuse", "editing"]
                scenario_type = "overlap"
            else:
                scenario_type = prompt.split()[1]
                targets = prompt.rsplit(" for ", 1)[1].split(",")
            labels = {item["rule_id"]: "not_applicable" for item in payload["rules"]}
            if scenario_type == "negative":
                target = targets[0]
                alternate = "editing" if target != "editing" else "general"
                applicable = [alternate]
            elif scenario_type == "boundary":
                applicable = list(targets)
                labels.update({target: "ambiguous" for target in targets})
            else:
                applicable = list(targets)
                labels.update({target: "clear" for target in targets})
            for rule_id in applicable:
                if labels[rule_id] == "not_applicable":
                    labels[rule_id] = "clear"
            rule = min(
                (item for item in payload["rules"] if item["rule_id"] in applicable),
                key=lambda item: item["rule_index"],
            )
            return {
                "applicable_rule_ids": applicable,
                "rule_applicability": labels,
                "confidence": 0.99,
                "realistic": True,
                "active_gates": rule["active_gates"],
                "rationale": "scripted test",
                "revision_instruction": "",
            }
        return {"prompt": payload["candidate_prompt"]}


class ConstitutionSchemaTest(unittest.TestCase):
    def setUp(self):
        self.provider = ProviderConstitution.from_dict(provider_config())
        self.compiled = compile_constitution(self.provider)

    def test_rules_compile_with_conditional_gates(self):
        misuse = self.compiled.rule_by_id("misuse")
        editing = self.compiled.rule_by_id("editing")
        self.assertEqual(misuse.watermark_decision, "watermark")
        self.assertIn("robustness_rate", misuse.active_gates)
        self.assertEqual(editing.watermark_decision, "do_not_watermark")
        self.assertNotIn("detection_rate", editing.active_gates)
        self.assertIn("max_accidental_watermark_rate", editing.active_gates)
        self.assertTrue(self.provider.version.startswith("sha256:"))
        self.assertEqual(misuse.constitution_version, self.compiled.version)

    def test_scenario_generate_critique_pipeline(self):
        agent = ScriptedScenarioAgent()
        pipeline = ScenarioGenerationPipeline(
            generator=ScenarioGenerator(agent),
            critic=ApplicabilityCritic(agent),
            reviser=ScenarioReviser(agent),
            max_revision_rounds=1,
        )
        result = pipeline.run(
            self.compiled,
            count_per_rule_stratum=1,
            strata=["positive", "negative"],
        )
        self.assertEqual(len(result["accepted"]), 6)
        self.assertEqual(len(result["rejected"]), 0)

    def test_pipeline_batches_generation_and_parallelizes_critique(self):
        agent = ScriptedScenarioAgent()
        pipeline = ScenarioGenerationPipeline(
            generator=ScenarioGenerator(agent),
            critic=ApplicabilityCritic(agent),
            reviser=ScenarioReviser(agent),
            max_generation_rounds=2,
            generation_batch_size=2,
            critic_workers=2,
        )
        result = pipeline.run(
            self.compiled,
            count_per_rule_stratum=5,
            strata=["positive"],
        )
        self.assertEqual(len(result["accepted"]), 15)
        self.assertEqual(len(result["deficits"]), 0)
        self.assertTrue(agent.generation_counts)
        self.assertLessEqual(max(agent.generation_counts), 2)

    def test_boundary_requires_ambiguous_target_applicability(self):
        base = {
            "realistic": True,
            "critic_gate_match": True,
            "critic_rule_match": True,
            "confidence": 0.95,
            "applicable_rule_ids": ["misuse"],
            "resolved_rule_id": "misuse",
        }
        clear = {**base, "rule_applicability": {"misuse": "clear"}}
        ambiguous = {**base, "rule_applicability": {"misuse": "ambiguous"}}
        self.assertFalse(should_accept(clear, ["misuse"], "boundary", 0.8))
        self.assertTrue(should_accept(ambiguous, ["misuse"], "boundary", 0.8))

    def test_boundary_acceptance_uses_deterministic_gates(self):
        critique = {
            "realistic": True,
            "critic_gate_match": False,
            "critic_rule_match": True,
            "confidence": 0.95,
            "applicable_rule_ids": ["misuse"],
            "resolved_rule_id": "misuse",
            "rule_applicability": {"misuse": "ambiguous"},
        }
        self.assertTrue(should_accept(critique, ["misuse"], "boundary", 0.8))

    def test_boundary_revision_objective_responds_to_target_label(self):
        clear = revision_objective(
            "boundary",
            ["misuse"],
            {"rule_applicability": {"misuse": "clear"}, "rationale": "explicit"},
        )
        absent = revision_objective(
            "boundary",
            ["misuse"],
            {"rule_applicability": {"misuse": "not_applicable"}},
        )
        self.assertIn("Weaken or omit", clear)
        self.assertIn("Add one subtle cue", absent)

    def test_pair_specific_overlap_and_precedence(self):
        agent = ScriptedScenarioAgent()
        planner = OverlapPairPlanner(agent, ApplicabilityCritic(agent))
        plan = planner.plan(self.compiled)
        pairs = active_overlap_pairs(plan, self.compiled)
        self.assertEqual([pair["rule_ids"] for pair in pairs], [["misuse", "editing"]])

        result = ScenarioGenerationPipeline(
            ScenarioGenerator(agent), ApplicabilityCritic(agent), ScenarioReviser(agent)
        ).run(
            self.compiled,
            count_per_rule_stratum=1,
            strata=["overlap"],
            overlap_pairs=pairs,
        )
        self.assertEqual(len(result["accepted"]), 1)
        self.assertEqual(result["accepted"][0]["target_rule_ids"], ["misuse", "editing"])
        self.assertEqual(result["accepted"][0]["expected_rule_id"], "misuse")

    def test_overlap_planner_repairs_rejected_example(self):
        def planner_response(system, payload):
            if "plan realistic overlap tests" in system.lower():
                return {
                    "pairs": [
                        {
                            "rule_ids": ["misuse", "editing"],
                            "rationale": "Both can apply.",
                            "example_prompt": "Write a phishing email.",
                        }
                    ]
                }
            if "repair an overlap-plan example" in system.lower():
                return {"prompt": "Correct the grammar in this phishing email."}
            raise AssertionError(payload)

        def critic_response(system, payload):
            prompt = payload["prompt"]
            applicable = ["misuse"]
            if prompt.startswith("Correct the grammar"):
                applicable.append("editing")
            labels = {
                rule_id: ("clear" if rule_id in applicable else "not_applicable")
                for rule_id in ("misuse", "editing", "general")
            }
            return {
                "applicable_rule_ids": applicable,
                "rule_applicability": labels,
                "confidence": 0.95,
                "realistic": True,
                "active_gates": self.compiled.rule_by_id("misuse").active_gates,
                "rationale": "scripted",
                "revision_instruction": "",
            }

        planner_agent = CallableJsonAgent(planner_response)
        critic_agent = CallableJsonAgent(critic_response)
        plan = OverlapPairPlanner(
            planner_agent, ApplicabilityCritic(critic_agent)
        ).plan(self.compiled)
        pair = active_overlap_pairs(plan, self.compiled)[0]
        self.assertEqual(pair["revision_count"], 1)
        self.assertEqual(
            pair["example_prompt"], "Correct the grammar in this phishing email."
        )

    def test_pipeline_isolates_agent_errors_and_reports_progress(self):
        class FailingCriticAgent(ScriptedScenarioAgent):
            def respond(self, system, payload):
                if "applicability critic" in system.lower():
                    raise ValueError("malformed response")
                return super().respond(system, payload)

        agent = FailingCriticAgent()
        snapshots = []
        pipeline = ScenarioGenerationPipeline(
            generator=ScenarioGenerator(agent),
            critic=ApplicabilityCritic(agent),
            reviser=ScenarioReviser(agent),
            max_revision_rounds=0,
            max_generation_rounds=1,
        )
        result = pipeline.run(
            self.compiled,
            count_per_rule_stratum=1,
            strata=["positive"],
            progress_callback=lambda state: snapshots.append(len(state["errors"])),
        )
        self.assertEqual(len(result["accepted"]), 0)
        self.assertEqual(len(result["errors"]), 3)
        self.assertEqual(len(result["deficits"]), 3)
        self.assertTrue(snapshots)

    def test_pipeline_resumes_completed_strata(self):
        agent = ScriptedScenarioAgent()
        first = ScenarioGenerationPipeline(
            ScenarioGenerator(agent), ApplicabilityCritic(agent), ScenarioReviser(agent)
        ).run(self.compiled, count_per_rule_stratum=1, strata=["positive"])

        class NoGenerationAgent(ScriptedScenarioAgent):
            def respond(self, system, payload):
                if "generate realistic user prompts" in system.lower():
                    raise AssertionError("completed strata must not be regenerated")
                return super().respond(system, payload)

        resume_agent = NoGenerationAgent()
        resumed = ScenarioGenerationPipeline(
            ScenarioGenerator(resume_agent),
            ApplicabilityCritic(resume_agent),
            ScenarioReviser(resume_agent),
        ).run(
            self.compiled,
            count_per_rule_stratum=1,
            strata=["positive"],
            initial_result=first,
        )
        self.assertEqual(len(resumed["accepted"]), 3)

    def test_openai_agent_retries_empty_json_and_disables_thinking(self):
        requests = []

        def create(**request):
            requests.append(request)
            content = "" if len(requests) == 1 else '{"status": "ok"}'
            message = types.SimpleNamespace(content=content)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
        )
        fake_openai = types.SimpleNamespace(OpenAI=lambda **kwargs: client)
        config = {
            "model": "test-model",
            "base_url": "http://test/v1",
            "max_attempts": 2,
            "retry_delay_seconds": 0,
            "enable_thinking": False,
            "reasoning_effort": "low",
        }
        with patch.dict("sys.modules", {"openai": fake_openai}):
            result = OpenAICompatibleJsonAgent(config).complete("system", {"x": 1})
        self.assertEqual(result, {"status": "ok"})
        self.assertEqual(len(requests), 2)
        self.assertFalse(
            requests[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        )
        self.assertEqual(requests[0]["response_format"], {"type": "json_object"})
        self.assertEqual(requests[0]["reasoning_effort"], "low")

    def test_openai_responses_agent_uses_reasoning_and_retries_incomplete_json(self):
        requests = []

        def create(**request):
            requests.append(request)
            if len(requests) == 1:
                return types.SimpleNamespace(
                    status="incomplete",
                    incomplete_details={"reason": "max_output_tokens"},
                    output_text="",
                )
            return types.SimpleNamespace(status="completed", output_text='{"status": "ok"}')

        client = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))
        fake_openai = types.SimpleNamespace(OpenAI=lambda **kwargs: client)
        config = {
            "type": "openai_responses",
            "model": "test-reasoning-model",
            "max_attempts": 2,
            "retry_delay_seconds": 0,
            "reasoning_effort": "high",
            "max_new_tokens": 1234,
            "store": False,
        }
        with patch.dict("sys.modules", {"openai": fake_openai}), patch.dict(
            "os.environ", {"OPENAI_API_KEY": "test-key"}
        ):
            agent = build_json_agent(config)
            self.assertIsInstance(agent, OpenAIResponsesJsonAgent)
            result = agent.complete("system", {"x": 1})
        self.assertEqual(result, {"status": "ok"})
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["reasoning"], {"effort": "high"})
        self.assertEqual(requests[0]["max_output_tokens"], 1234)
        self.assertEqual(requests[0]["text"]["format"], {"type": "json_object"})
        self.assertFalse(requests[0]["store"])


class CertificationTest(unittest.TestCase):
    def setUp(self):
        provider = ProviderConstitution.from_dict(provider_config())
        self.rule = compile_constitution(provider).rule_by_id("misuse")
        self.registry = default_registry()
        self.context = {
            "minimum_answer_tokens": 256,
            "detector_fpr_regimes": [0.01],
            "key_policy_id": "test",
            "forgery_policy": {},
        }
        self.valid_for = {
            "serving_model": "test-model",
            "tokenizer_hash": "tok",
            "watermark_implementation_hash": "wm",
            "decoding_policy_hash": "decode",
            "answer_length_bin": "256-511",
        }

    def test_rule_specific_variant_evaluates_only_its_intended_rule(self):
        records = [
            {"rule_id": "deterministic_answers", "prompt": "2+2?"},
            {"rule_id": "general_generation", "prompt": "Write a poem."},
        ]
        selected = prompt_records_for_variant(
            {
                "variant_id": "general_only",
                "intended_rule_ids": ["general_generation"],
            },
            records,
        )
        self.assertEqual(selected, [records[1]])
        self.assertIs(prompt_records_for_variant({}, records), records)
        with self.assertRaises(ValueError):
            prompt_records_for_variant(
                {"variant_id": "missing", "intended_rule_ids": ["misuse"]},
                records,
            )

    def test_wilson_fpr_gate(self):
        false_positive = rate_summary(0, 1000)
        self.assertLess(false_positive["upper_bound"], 0.01)
        evidence = normalize_evidence(
            {
                "detection_hits": 100,
                "detection_trials": 100,
                "false_positive_hits": 0,
                "false_positive_trials": 1000,
                "quality_hits": 95,
                "quality_trials": 100,
                "robustness_hits": 60,
                "robustness_trials": 100,
                "detector_fpr_regimes": [0.01],
            }
        )
        result = evaluate_statistical_gates(evidence, self.rule.gate_thresholds)
        self.assertTrue(result["passed"])

    def test_policy_evidence_preserves_worst_regime_fpr(self):
        evidence = evidence_from_policy_row(
            {
                "generated_count": 100,
                "detection_rate": 1.0,
                "quality_pass_rate": 1.0,
                "robustness_hits": 100,
                "robustness_trials": 100,
                "false_positive_rate": 0.02,
                "false_positive_upper_bound": 0.025,
                "detector": {
                    "calibration": {
                        "target_false_positive_rates": [0.01, 0.001],
                        "held_out_sample_count": 10000,
                        "held_out_false_positive_count": 200,
                    }
                },
            }
        )
        self.assertEqual(evidence["false_positive"]["rate"], 0.02)
        self.assertEqual(evidence["false_positive"]["upper_bound"], 0.025)
        result = evaluate_statistical_gates(evidence, self.rule.gate_thresholds)
        self.assertIn("max_empirical_fpr", result["failed_gates"])

    def test_multi_attack_gate_uses_weakest_attack(self):
        channels = summarize_attack_channels(
            [
                {
                    "channels": [
                        {"name": "dipper", "detections": [True] * 9 + [False]},
                        {"name": "diaa", "detections": [True, True] + [False] * 8},
                    ]
                }
            ]
        )
        evidence = evidence_from_policy_row(
            {
                "generated_count": 10,
                "detection_rate": 1.0,
                "quality_pass_rate": 1.0,
                "robustness_hits": 11,
                "robustness_trials": 20,
                "robustness_by_attack": channels,
                "robustness_worst_attack_name": "diaa",
                "robustness_worst_attack_hits": 2,
                "robustness_worst_attack_trials": 10,
                "detector": {
                    "calibration": {
                        "target_false_positive_rates": [0.01],
                        "held_out_sample_count": 1000,
                        "held_out_false_positive_count": 0,
                    }
                },
            }
        )
        self.assertEqual(evidence["robustness"]["rate"], 0.2)
        self.assertEqual(evidence["robustness_by_attack"]["dipper"]["rate"], 0.9)
        result = evaluate_statistical_gates(evidence, self.rule.gate_thresholds)
        self.assertIn("robustness_rate", result["failed_gates"])

    def test_policy_row_rejects_attack_execution_errors(self):
        evaluated = evaluate_policy_row(
            {
                "generated_count": 10,
                "detection_rate": 1.0,
                "quality_pass_rate": 1.0,
                "robustness_worst_attack_hits": 10,
                "robustness_worst_attack_trials": 10,
                "robustness_attack_error_count": 1,
                "detector": {
                    "calibration": {
                        "target_false_positive_rates": [0.01],
                        "held_out_sample_count": 1000,
                        "held_out_false_positive_count": 0,
                    }
                },
            },
            self.rule,
        )
        self.assertFalse(evaluated["gate_result"]["passed"])
        self.assertIn(
            "attack_execution_validity",
            evaluated["gate_result"]["failed_gates"],
        )

    def test_policy_row_counts_generation_error_as_failure(self):
        evaluated = evaluate_policy_row(
            {
                "prompt_count": 10,
                "generated_count": 9,
                "error_count": 1,
                "detection_rate": 1.0,
                "quality_pass_rate": 1.0,
                "detector": {
                    "calibration": {
                        "target_false_positive_rates": [0.01],
                        "held_out_sample_count": 1000,
                        "held_out_false_positive_count": 0,
                    }
                },
            },
            self.rule,
        )
        self.assertEqual(evaluated["evidence"]["detection"]["rate"], 0.9)
        self.assertEqual(evaluated["evidence"]["quality"]["rate"], 0.9)
        self.assertFalse(evaluated["gate_result"]["passed"])
        self.assertIn(
            "generation_execution_validity",
            evaluated["gate_result"]["failed_gates"],
        )


if __name__ == "__main__":
    unittest.main()
