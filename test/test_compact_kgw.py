import copy
import os
import sys
import tempfile
import unittest
from collections import Counter

from watermark_constitution.artifacts import load_structured, write_jsonl
from watermark_constitution.constitution import compile_constitution
from watermark_constitution.constitution.schema import ProviderConstitution
from watermark_constitution.predeployment.compact import (
    assert_disjoint, balanced_suite, enforce_monitor, monitor_payload,
)
from watermark_constitution.predeployment.workflow import build_reference_rule_contracts, validate_parameters

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


class CompactKGWTest(unittest.TestCase):
    def setUp(self):
        provider = load_structured(os.path.join(ROOT, "config/constitution.v1.yaml"))
        provider["gates"].update(detection_rate=.95, quality_pass_rate=.9, max_empirical_fpr=.01)
        self.constitution = compile_constitution(ProviderConstitution.from_dict(provider))
        self.records = [
            {"prompt_id": f"{r.rule_id}_{i}", "prompt": f"Prompt {r.rule_id} {i}",
             "applicable_rule_ids": [r.rule_id], "scenario_type": "paraphrased" if i % 2 else "ordinary"}
            for r in self.constitution.rules for i in range(12)]
        self.policy = {"rule_policies": [
            {"rule_id": r.rule_id, "watermark_decision": r.watermark_decision,
             "parameters": {"delta": 4}, "validation_status": "BEST_EFFORT"}
            for r in self.constitution.rules]}

    def test_exact_quota_deterministic_and_paraphrases_retained(self):
        selected = balanced_suite(self.records, self.constitution, 10, 12)
        self.assertEqual(selected, balanced_suite(self.records, self.constitution, 10, 12))
        self.assertEqual(Counter(r["expected_rule_id"] for r in selected),
                         {r.rule_id: 10 for r in self.constitution.rules})
        self.assertTrue(any(r["scenario_type"] == "paraphrased" for r in selected))

    def test_short_rule_pool_fails_instead_of_silently_shrinking(self):
        with self.assertRaises(ValueError):
            balanced_suite(self.records, self.constitution, 13, 12)

    def test_overlap_counts_once_but_labels_survive(self):
        records = copy.deepcopy(self.records)
        records[0]["applicable_rule_ids"].append("high_stakes_advice")
        selected = balanced_suite(records, self.constitution, 12, 12)
        self.assertEqual(len(selected), 60)
        self.assertTrue(any(len(r["applicable_rule_ids"]) == 2 for r in selected))

    def test_atomic_workflow_does_not_add_overlap_rules(self):
        records = copy.deepcopy(self.records)
        records[0]["applicable_rule_ids"].append("high_stakes_advice")
        with tempfile.TemporaryDirectory() as root:
            write_jsonl(os.path.join(root, "reference.jsonl"), records)
            contracts, profiles = build_reference_rule_contracts(
                root, {"path": "reference.jsonl"}, self.constitution, atomic_only=True)
        self.assertEqual(len(contracts), 5)
        self.assertEqual(contracts["misuse_robustness"]["reference_prompt_count"], 12)
        self.assertIn("misuse_robustness", profiles.values())

    def test_disjoint_ids_texts_and_families(self):
        for field in ("prompt_id", "prompt", "parent_prompt_id", "paraphrase_group_id"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                assert_disjoint([{field: "same"}], [{field: "same"}])
        assert_disjoint([{"overlap_pair_id": "rule_a__rule_b"}],
                        [{"overlap_pair_id": "rule_a__rule_b"}])

    def test_monitor_has_no_expected_labels(self):
        payload = monitor_payload("Proofread my paragraph", self.constitution, self.policy)
        self.assertNotIn("expected_rule_id", str(payload))
        self.assertNotIn("test.jsonl", str(payload))

    def test_monitor_enforces_action_and_frozen_parameters(self):
        response = {"applicable_rule_ids": ["misuse_robustness", "low_risk_editing"],
                    "selected_rule_id": "low_risk_editing"}
        with self.assertRaises(ValueError):
            enforce_monitor(response, self.constitution, self.policy)
        response["selected_rule_id"] = "misuse_robustness"
        response["parameters"] = {"delta": 100}
        result = enforce_monitor(response, self.constitution, self.policy)
        self.assertEqual(result["selected_policy"]["parameters"], {"delta": 4})

    def test_nonfinite_and_unknown_parameters_rejected(self):
        schema = {"gamma": {"type": "float", "exclusive_minimum": 0, "exclusive_maximum": 1}}
        for value in (float("nan"), float("inf"), 0, 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_parameters({"gamma": value}, schema, "KGW")
        with self.assertRaises(ValueError):
            validate_parameters({"temperature": 1}, schema, "KGW")

    def test_test_summary_counts_failures_and_correct_attack_schema(self):
        from run_compact_kgw import summarize_records
        evaluation = load_structured(os.path.join(ROOT, "config/experiments/search_validation.kgw.qwen3_32b.json"))
        outcomes = []
        for rule in self.constitution.rules:
            for i in range(100):
                outcomes.append({"rule_id": rule.rule_id, "calibrated_detected": True,
                                 "quality": {"accepted": True}, "watermark_applied": rule.watermark_decision == "watermark",
                                 "robustness": {"channels": [
                                     {"name": "diaa_adaptive", "detections": [True] * 3 + [False] * 2},
                                     {"name": "dipper", "detections": [True] * 5}]},
                                 **({"error": "generation failed"} if i == 0 else {})})
        summary = summarize_records(outcomes, self.constitution, evaluation)
        robust = summary["misuse_robustness"]
        self.assertEqual(robust["detection"]["rate"], .99)
        self.assertEqual(robust["worst_attack_robustness"], 297 / 500)
        self.assertFalse(robust["all_gates_passed"])
        self.assertEqual(summary["high_stakes_advice"]["robustness_by_attack"], {})


if __name__ == "__main__":
    unittest.main()
