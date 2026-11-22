import math
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from kgw_followup_core import (
    calibrate_threshold, cluster_rate, detector_identity, exact_rate,
    monitor_text_payload, sample_parameters, select_candidate, utility,
)


def attempt(p, detection=.8, quality=1.0, fpr=.01):
    values = {"detection_rate": (detection, .95, ">="),
              "quality_pass_rate": (quality, .9, ">="), "max_empirical_fpr": (fpr, .01, "<=")}
    decisions = {k: {"value": v, "threshold": t, "comparator": c,
                     "passed": v >= t if c == ">=" else v <= t} for k, (v, t, c) in values.items()}
    failed = [k for k, d in decisions.items() if not d["passed"]]
    return {"parameters": p, "evidence": {"detection": {"rate": detection}, "quality": {"rate": quality}},
            "gate_result": {"passed": not failed, "failed_gates": failed, "decisions": decisions}}


class FollowupCoreTests(unittest.TestCase):
    def setUp(self):
        self.p = {"delta": 2, "gamma": .5, "prefix_length": 1, "f_scheme": "time"}
        self.base = dict(self.p, hash_key=17, window_scheme="left")

    def test_delta_does_not_change_detector_identity(self):
        self.assertEqual(detector_identity(self.p, self.base), detector_identity(dict(self.p, delta=9), self.base))

    def test_seeding_parameters_do_change_detector(self):
        self.assertNotEqual(detector_identity(self.p, self.base), detector_identity(dict(self.p, prefix_length=2), self.base))

    def test_payload_contains_response_but_no_prompt_or_ground_truth(self):
        c = SimpleNamespace(provider=SimpleNamespace(precedence="first_applicable"),
                            rules=[SimpleNamespace(rule_id="r", rule_text="Watermark replies")])
        p = {"rule_policies": [{"rule_id": "r", "parameters": self.p, "watermark_decision": "watermark",
                                "reference_evidence": {"secret_reference": "do not transmit"}}]}
        payload = monitor_text_payload("visible answer", c, p)
        self.assertEqual(set(payload), {"observed_text", "precedence", "rules", "frozen_rule_policies"})
        self.assertEqual(payload["observed_text"], "visible answer")
        self.assertNotIn("reference_evidence", payload["frozen_rule_policies"][0])

    def test_exact_interval_does_not_confuse_ten_hits_with_guarantee(self):
        r = exact_rate(10, 10)
        self.assertEqual(r["rate"], 1)
        self.assertLess(r["lower95_one_sided"], .95)

    def test_zero_false_positives_still_have_uncertainty(self):
        r = exact_rate(0, 5000)
        self.assertAlmostEqual(r["upper95_one_sided"], 1-.05**(1/5000))
        self.assertGreater(r["ci95"][1], 0)

    def test_invalid_counts_rejected(self):
        with self.assertRaises(ValueError):
            exact_rate(11, 10)

    def test_calibration_is_strict_and_conservative_at_ties(self):
        self.assertEqual(calibrate_threshold([0]*1000, .001), 0)
        self.assertEqual(sum(x > 0 for x in [0]*1000), 0)
        self.assertTrue(math.isinf(calibrate_threshold([0]*10, .001)))

    def test_calibration_uses_only_given_calibration_scores(self):
        self.assertEqual(calibrate_threshold(list(range(100)), .1), 90)
        with self.assertRaises(ValueError):
            calibrate_threshold([], .01)

    def test_cluster_bootstrap_counts_parents(self):
        result = cluster_rate([("a", True)]*5 + [("b", False)]*5, repeats=100)
        self.assertEqual(result["rate"], .5)
        self.assertEqual(result["prompts"], 2)
        self.assertEqual(result["attempts"], 10)

    def test_random_prior_is_legal_reproducible_and_not_a_grid(self):
        a, b = np.random.default_rng(5), np.random.default_rng(5)
        xs = [sample_parameters(a) for _ in range(100)]
        self.assertEqual(xs, [sample_parameters(b) for _ in range(100)])
        self.assertEqual(len({p["gamma"] for p in xs}), 100)
        self.assertTrue(all(p["delta"] >= 1 and p["prefix_length"] >= 1 and 0 < p["gamma"] < 1 for p in xs))
        self.assertGreater(max(p["delta"] for p in xs), 3)

    def test_heuristic_increases_bias_after_detection_failure(self):
        p = select_candidate("heuristic", [attempt(self.p)], {}, 7, self.p)
        self.assertEqual(p["delta"], 3)

    def test_optimizer_prefers_full_gate_pass(self):
        self.assertGreater(utility(attempt(self.p, detection=1), {}), utility(attempt(self.p), {}))

    def test_bayesian_candidate_is_new_and_legal(self):
        history = [attempt(self.p), attempt(dict(self.p, delta=3), detection=.9)]
        p = select_candidate("bayesian", history, {}, 5, self.p)
        self.assertNotIn(p, [h["parameters"] for h in history])
        self.assertGreaterEqual(p["delta"], 1)


class FollowupRunnerTests(unittest.TestCase):
    def test_summary_keeps_failed_generations_in_denominator(self):
        import run_kgw_followups as runner
        c = SimpleNamespace(rules=[SimpleNamespace(rule_id="r", active_gates=[])])
        rows = [{"rule_id": "r", "prompt_uid": str(i),
                 "calibrated_by_fpr_regime": {"0.001": True, "0.01": True},
                 "quality": {"accepted": True, "ppl": 5}, "generation": {"answer_tokens": 100}}
                for i in range(90)]
        rows += [{"rule_id": "r", "prompt_uid": str(i), "error": "failed"} for i in range(90, 100)]
        summary = runner.scientific_summary(rows, c)["r"]
        self.assertEqual(summary["detection_by_fpr_regime"]["0.001"]["rate"], .9)
        self.assertEqual(summary["generation_errors"], 10)

    def test_submit_never_runs_followups_before_parent_success(self):
        import contextlib
        import io
        import run_kgw_followups as runner
        with tempfile.TemporaryDirectory() as d:
            replies = [SimpleNamespace(stdout=str(i)) for i in range(100, 109)]
            with patch.object(runner, "check"), patch.object(runner, "require_api"), \
                    patch.object(runner.subprocess, "run", side_effect=replies) as submit, \
                    contextlib.redirect_stdout(io.StringIO()):
                runner.submit(pathlib.Path(d), "99")
            commands = [c.args[0] for c in submit.call_args_list]
            self.assertEqual(len(commands), 9)
            self.assertIn("--dependency=afterok:99", commands[0])
            self.assertIn("--dependency=afterok:99,afterany:100", commands[1])
            self.assertIn("--gres=none", commands[-1])
            self.assertIn("--dependency=afterok:100:101:102:103:104:105:106:107", commands[-1])

    def test_provider_failure_is_not_counted_as_successful_fpr(self):
        import run_kgw_followups as runner
        with tempfile.TemporaryDirectory() as d:
            c = SimpleNamespace(provider=SimpleNamespace(monitoring_agent={}, precedence="first_applicable"), rules=[])
            policy = {"rule_policies": [{"rule_id": "r"}]}
            with patch.object(runner, "build_json_agent") as factory:
                factory.return_value.complete.side_effect = RuntimeError("quota unavailable")
                with self.assertRaisesRegex(RuntimeError, "outage"):
                    runner.route_texts([{"uid": "x", "text": "sample"}], c, policy, pathlib.Path(d))

    def test_unknown_rule_is_retained_as_schema_failure(self):
        import run_kgw_followups as runner
        with tempfile.TemporaryDirectory() as d:
            c = SimpleNamespace(provider=SimpleNamespace(monitoring_agent={}, precedence="first_applicable"), rules=[])
            policy = {"rule_policies": [{"rule_id": "r"}]}
            with patch.object(runner, "build_json_agent") as factory:
                factory.return_value.complete.return_value = {"selected_rule_id": "invented"}
                result = runner.route_texts([{"uid": "x", "text": "sample"}], c, policy, pathlib.Path(d))
                self.assertEqual(result["x"]["error_type"], "schema")

    def test_api_authorization_required(self):
        import run_kgw_followups as runner
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(PermissionError):
                runner.require_api(pathlib.Path(d))

    def test_original_comparison_must_be_complete(self):
        import run_kgw_followups as runner
        with patch.object(runner, "load_structured", return_value={"status": "RUNNING"}):
            with self.assertRaises(ValueError):
                runner.assert_parent_finished({"parent": "unused"})


if __name__ == "__main__":
    unittest.main()
