import json
import os
import tempfile
import unittest

from watermark_constitution.datasets import load_natural_texts
from watermark_constitution.reference import (
    assert_disjoint,
    partition_natural_texts,
    stratified_prompt_sample,
)


class NullReferenceTest(unittest.TestCase):
    def test_natural_splits_are_exact_deduplicated_and_disjoint(self):
        texts = ["alpha", "beta", "alpha", "gamma", "delta", "epsilon"]
        lengths = [3, 3, 3, 3, 3, 3]
        splits = partition_natural_texts(
            texts,
            lengths,
            {"calibration": 2, "held_out": 2},
            min_tokens=2,
            max_tokens=4,
            seed=7,
            source_name="test",
        )
        self.assertEqual(len(splits["calibration"]), 2)
        self.assertEqual(len(splits["held_out"]), 2)
        assert_disjoint(splits, "text_id")
        self.assertEqual(
            len({item["text_id"] for values in splits.values() for item in values}),
            4,
        )

    def test_stratified_sample_round_robins_cells(self):
        records = []
        for rule in ("a", "b"):
            for index in range(4):
                records.append(
                    {
                        "prompt_id": f"{rule}-{index}",
                        "target_rule_id": rule,
                        "scenario_type": "positive",
                    }
                )
        sampled = stratified_prompt_sample(records, count=4, seed=3)
        self.assertEqual(
            {item["target_rule_id"] for item in sampled}, {"a", "b"}
        )

    def test_jsonl_text_loader_respects_offset_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "texts.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                for index in range(4):
                    handle.write(json.dumps({"text": f"text-{index}"}) + "\n")
            values = load_natural_texts(
                {
                    "type": "jsonl",
                    "path": path,
                    "text_field": "text",
                    "offset": 1,
                    "num_samples": 2,
                }
            )
        self.assertEqual(values, ["text-1", "text-2"])


if __name__ == "__main__":
    unittest.main()
