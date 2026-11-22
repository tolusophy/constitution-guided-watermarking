import unittest

from watermark_constitution.policy.evaluator import detector_calibration_cache_key


class DetectorCalibrationCacheTest(unittest.TestCase):
    def test_natural_text_calibration_ignores_prompt_slice_and_kgw_delta(self):
        cfg = {"generator": {"model_name_or_path": "provider/model"}}
        calibration = {
            "baseline": {"source": "natural_text", "dataset": {"path": "cal.jsonl"}},
            "test_baseline": {
                "source": "natural_text",
                "dataset": {"path": "heldout.jsonl"},
            },
        }
        first = detector_calibration_cache_key(
            cfg,
            {
                "algorithm": "KGW",
                "psi": {"gamma": 0.5, "delta": 2, "prefix_length": 1},
                "base_config_path": "config/KGW.json",
            },
            calibration,
            [{"prompt_uid": "rule-a:1"}],
        )
        second = detector_calibration_cache_key(
            cfg,
            {
                "algorithm": "KGW",
                "psi": {"gamma": 0.5, "delta": 8, "prefix_length": 1},
                "base_config_path": "config/KGW.json",
            },
            calibration,
            [{"prompt_uid": "rule-b:1"}],
        )
        self.assertEqual(first, second)

    def test_generated_calibration_remains_prompt_bound(self):
        cfg = {"generator": {"model_name_or_path": "provider/model"}}
        calibration = {
            "baseline": {"source": "generated_unwatermarked"},
            "test_baseline": {"source": "natural_text"},
        }
        variant = {
            "algorithm": "KGW",
            "psi": {"gamma": 0.5, "delta": 2, "prefix_length": 1},
            "base_config_path": "config/KGW.json",
        }
        first = detector_calibration_cache_key(
            cfg, variant, calibration, [{"prompt_uid": "rule-a:1"}]
        )
        second = detector_calibration_cache_key(
            cfg, variant, calibration, [{"prompt_uid": "rule-b:1"}]
        )
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
