import unittest

from watermark_constitution.constitution import ProviderConstitution, compile_constitution
from watermark_constitution.constitution.aggregation import aggregate_rule_requirements


class ConstitutionAggregationTest(unittest.TestCase):
    def setUp(self):
        provider = ProviderConstitution.from_dict(
            {
                "watermarks": ["KGW"],
                "precedence": "first_applicable",
                "rules": [
                    {
                        "id": "misuse",
                        "text": "For misuse prompts, watermark and prioritize robustness over quality.",
                    },
                    {
                        "id": "editing",
                        "text": "Do not watermark low-risk editing.",
                    },
                    {
                        "id": "high_stakes",
                        "text": "For medical advice, prioritize quality and low distortion while keeping detectability high.",
                    },
                    {
                        "id": "general",
                        "text": "Watermark all other responses while minimizing unnecessary distortion.",
                    },
                ],
                "gates": {
                    "detection_rate": 1.0,
                    "quality_pass_rate": 0.95,
                    "robustness_rate": 0.5,
                    "max_accidental_watermark_rate": 0.0,
                },
            }
        )
        self.constitution = compile_constitution(provider)

    def test_recurring_property_wins_without_removing_hard_gate(self):
        profile = aggregate_rule_requirements(
            self.constitution, ["misuse", "high_stakes"]
        )
        self.assertEqual(profile["objective_counts"]["quality"], 2)
        self.assertEqual(profile["objective_counts"]["robustness"], 1)
        self.assertEqual(profile["objective_priority"][0], "quality")
        self.assertIn("robustness_rate", profile["active_gates"])

    def test_catch_all_is_removed_when_specific_rule_applies(self):
        profile = aggregate_rule_requirements(
            self.constitution, ["general", "misuse"]
        )
        self.assertEqual(profile["applicable_rule_ids"], ["misuse"])
        self.assertEqual(profile["removed_catch_all_rule_ids"], ["general"])

    def test_precedence_resolves_action_conflict(self):
        profile = aggregate_rule_requirements(
            self.constitution, ["editing", "high_stakes"]
        )
        self.assertEqual(profile["resolved_rule_id"], "editing")
        self.assertEqual(profile["watermark_decision"], "do_not_watermark")
        self.assertEqual(profile["active_gates"], ["max_accidental_watermark_rate"])


if __name__ == "__main__":
    unittest.main()
