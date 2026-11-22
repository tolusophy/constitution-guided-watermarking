import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from watermark_constitution.constitution.compiler import gates_for_objectives
from watermark_constitution.objectives.task_quality import TaskQualityJudge, build_task_quality_judge, not_worse
from watermark_constitution.policy.evaluator import summary_row


class FakeAgent:
    def __init__(self, result):
        self.result = result

    def complete(self, system, payload):
        return self.result


class TaskQualityGateTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        path = Path(self.dir.name) / 'unmarked.jsonl'
        path.write_text(json.dumps({'prompt_uid': 'p1', 'response': 'four'}) + '\n')
        self.cfg = {'enabled': True, 'unwatermarked_answers': [str(path)], 'judge': {'model': 'x'}, 'seed': 1}

    def tearDown(self):
        self.dir.cleanup()

    def test_not_worse_rules(self):
        self.assertTrue(not_worse({'watermarked': 'pass', 'unwatermarked': 'pass'}, 'tie'))
        self.assertFalse(not_worse({'watermarked': 'pass', 'unwatermarked': 'pass'}, 'unwatermarked'))
        self.assertFalse(not_worse({'watermarked': 'fail', 'unwatermarked': 'pass'}, 'tie'))
        self.assertTrue(not_worse({'watermarked': 'fail', 'unwatermarked': 'fail'}, 'watermarked'))

    def test_judge_maps_sides_and_skips_unpaired(self):
        judge = TaskQualityJudge(self.cfg)
        first = judge._watermarked_first('p1')
        # The judge prefers whichever answer is shown as A; map it back to the right side.
        with patch('watermark_constitution.agents.build_json_agent',
                   return_value=FakeAgent({'preference': 'A', 'correct_A': 'pass', 'correct_B': 'pass'})):
            result = judge.judge('p1', 'What is 2+2?', '4')
        self.assertEqual(result['preference'], 'watermarked' if first else 'unwatermarked')
        self.assertEqual(result['not_worse'], first)
        self.assertIsNone(judge.judge('missing', 'q', 'a'))

    def test_judge_fails_closed(self):
        judge = TaskQualityJudge(self.cfg)
        with patch('watermark_constitution.agents.build_json_agent', side_effect=RuntimeError('api down')):
            self.assertFalse(judge.judge('p1', 'q', 'a')['not_worse'])

    def test_disabled_by_default(self):
        self.assertIsNone(build_task_quality_judge({'policy': {}}))

    def test_summary_row_counts(self):
        variant = {'variant_id': 'v', 'algorithm': 'KGW', 'config_path': 'c', 'base_config_path': 'b', 'psi': {}}
        records = [{'task_quality': {'not_worse': True}}, {'task_quality': {'not_worse': False}}, {}]
        row = summary_row(variant, records, slice_name='overall')
        self.assertEqual((row['task_correct_hits'], row['task_trials'], row['task_accuracy']), (1, 2, 0.5))

    def test_gate_activates_for_quality_only_when_declared(self):
        self.assertIn('task_accuracy', gates_for_objectives({'task_accuracy': 0.6}, ['detectability', 'quality'], 'watermark'))
        self.assertNotIn('task_accuracy', gates_for_objectives({'quality_pass_rate': 0.9}, ['detectability', 'quality'], 'watermark'))


if __name__ == '__main__':
    unittest.main()
