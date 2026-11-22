import unittest

from watermark_constitution.constitution import compile_constitution
from watermark_constitution.constitution.schema import ProviderConstitution
from watermark_constitution.predeployment.splits import split_predeployment_prompts


class PredeploymentSplitTest(unittest.TestCase):
    def setUp(self):
        provider = ProviderConstitution.from_dict(
            {
                "watermarks": ["KGW"],
                "rules": [
                    {"id": "robust", "text": "Watermark misuse and prioritize robustness."},
                    {"id": "quality", "text": "Watermark factual answers and prioritize quality."},
                    {"id": "general", "text": "Watermark all other responses."},
                ],
                "gates": {
                    "detection_rate": 1.0,
                    "quality_pass_rate": 0.95,
                    "robustness_rate": 0.5,
                },
            }
        )
        self.constitution = compile_constitution(provider)

    def test_split_is_disjoint_deterministic_and_contract_stratified(self):
        records = []
        for index in range(24):
            rules = ["robust"] if index < 20 else ["robust", "quality"]
            records.append(
                {
                    "prompt_id": f"p{index}",
                    "prompt": f"prompt {index}",
                    "applicable_rule_ids": rules,
                    "scenario_type": "positive" if index % 2 else "paraphrase",
                    "expected_answer_length": "short" if index % 3 else "long",
                }
            )
        first = split_predeployment_prompts(records, self.constitution, 10, 7)
        second = split_predeployment_prompts(records, self.constitution, 10, 7)
        self.assertEqual(first, second)
        self.assertEqual(first["contract_counts"]["robust"]["search"], 10)
        overlap = "profile__quality__robust"
        self.assertEqual(first["contract_counts"][overlap]["search"], 2)
        search_ids = {item["prompt_id"] for item in first["search"]}
        validation_ids = {item["prompt_id"] for item in first["validation"]}
        self.assertFalse(search_ids & validation_ids)
        self.assertEqual(len(search_ids | validation_ids), 24)


if __name__ == "__main__":
    unittest.main()
