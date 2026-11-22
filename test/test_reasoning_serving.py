import unittest
import torch
from transformers import LogitsProcessor

from watermark_constitution.policy.compiler import evaluate_gates, score_row
from watermark_constitution.policy.serving import (
    AnswerOnlyWatermarkLogitsProcessor,
    AnswerTokenLimitStoppingCriteria,
    find_subsequence_end,
    split_reasoning_generation,
)


class RecordingProcessor(LogitsProcessor):
    def __init__(self):
        self.inputs = []

    def __call__(self, input_ids, scores):
        self.inputs.append(input_ids.clone())
        return scores + 1.0


class TokenIdTokenizer:
    def decode(self, token_ids, skip_special_tokens=False):
        values = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        return " ".join(str(value) for value in values)


class ReasoningServingTest(unittest.TestCase):
    def test_find_subsequence_end_returns_exclusive_boundary(self):
        self.assertEqual(find_subsequence_end([1, 2, 3, 4], [2, 3]), 3)
        self.assertIsNone(find_subsequence_end([1, 2, 3], [4]))

    def test_watermark_is_inactive_during_reasoning_and_resets_context(self):
        delegate = RecordingProcessor()
        processor = AnswerOnlyWatermarkLogitsProcessor(
            delegate=delegate,
            boundary_token_ids=[9],
            generation_start_index=2,
        )
        scores = torch.zeros((1, 16))

        unchanged = processor(torch.tensor([[40, 41, 5, 6]]), scores.clone())
        self.assertTrue(torch.equal(unchanged, scores))
        self.assertEqual(delegate.inputs, [])

        changed = processor(torch.tensor([[40, 41, 5, 6, 9, 7, 8]]), scores.clone())
        self.assertTrue(torch.equal(changed, torch.ones_like(scores)))
        self.assertEqual(delegate.inputs[0].tolist(), [[7, 8]])

    def test_answer_token_stopper_counts_only_visible_tokens(self):
        stopper = AnswerTokenLimitStoppingCriteria(
            boundary_token_ids=[9],
            generation_start_index=2,
            max_answer_tokens=2,
        )
        self.assertFalse(stopper(torch.tensor([[40, 41, 5, 6, 9, 7]]), None))
        self.assertTrue(stopper(torch.tensor([[40, 41, 5, 6, 9, 7, 8]]), None))

    def test_split_generation_returns_answer_only(self):
        result = split_reasoning_generation(
            tokenizer=TokenIdTokenizer(),
            generated_ids=torch.tensor([5, 6, 9, 7, 8]),
            boundary_token_ids=[9],
            watermarked=True,
            max_answer_tokens=2,
            store_reasoning=True,
        )
        self.assertTrue(result.boundary_found)
        self.assertEqual(result.reasoning, "5 6")
        self.assertEqual(result.answer, "7 8")
        self.assertEqual(result.reasoning_tokens, 2)
        self.assertEqual(result.answer_tokens, 2)
        self.assertTrue(result.answer_limit_reached)

    def test_compiler_scores_public_undetectability_and_gate(self):
        row = {
            "detection_rate": 0.9,
            "quality_pass_rate": 0.95,
            "post_attack_detection_rate": 0.6,
            "distinguishability_proxy": 0.2,
        }
        score, terms = score_row(row, {"public_undetectability": 1.0})
        self.assertAlmostEqual(score, 0.8)
        self.assertAlmostEqual(terms["public_undetectability"], 0.8)

        passed, decisions = evaluate_gates(
            row, {"max_public_distinguishability": 0.25}
        )
        self.assertTrue(passed)
        self.assertTrue(decisions["max_public_distinguishability"]["passed"])


if __name__ == "__main__":
    unittest.main()
