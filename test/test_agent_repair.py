import unittest

from watermark_constitution.predeployment.workflow import MAX_REPAIR_REQUESTS, _complete_with_repair


class FakeAgent:
    def __init__(self, responses):
        self.responses, self.payloads = list(responses), []

    def complete(self, system, payload):
        self.payloads.append(payload)
        return self.responses.pop(0)


def validate(raw):
    if raw.get("ok") is not True:
        raise ValueError("invalid expected_tradeoffs: unknown=['source_citations']")
    return raw["value"]


class RepairTests(unittest.TestCase):
    def test_valid_first_response_needs_no_repair(self):
        agent = FakeAgent([{"ok": True, "value": 1}])
        self.assertEqual(_complete_with_repair(agent, "s", {"task": "t"}, validate), (1, []))
        self.assertNotIn("repair_request", agent.payloads[0])

    def test_rejection_is_returned_to_agent_and_repaired(self):
        agent = FakeAgent([{"ok": False}, {"ok": True, "value": 2}])
        value, repairs = _complete_with_repair(agent, "s", {"task": "t"}, validate)
        self.assertEqual((value, len(repairs)), (2, 1))
        self.assertIn("source_citations", agent.payloads[1]["repair_request"]["rejected_reason"])
        self.assertEqual(agent.payloads[1]["task"], "t")

    def test_gives_up_after_bounded_repairs(self):
        agent = FakeAgent([{"ok": False}] * (MAX_REPAIR_REQUESTS + 1))
        with self.assertRaises(ValueError):
            _complete_with_repair(agent, "s", {}, validate)
        self.assertEqual(len(agent.payloads), MAX_REPAIR_REQUESTS + 1)


if __name__ == "__main__":
    unittest.main()
