import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "research", Path(__file__).resolve().parents[1] / "watermark_constitution/research.py")
research = importlib.util.module_from_spec(spec)
spec.loader.exec_module(research)


class ResearchTests(unittest.TestCase):
    def test_adapter_supplies_evidence_and_links_audit(self):
        from watermark_constitution.agents import OpenAIResponsesJsonAgent
        response = SimpleNamespace(status="completed", output_text='{"ok": true}', id="test")
        with TemporaryDirectory() as directory:
            config = {"model": "test", "research": {"enabled": True}, "audit_dir": directory}
            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-placeholder"}), \
                 patch("openai.OpenAI") as constructor, \
                 patch("watermark_constitution.research.research_evidence", return_value={
                     "request_hash": "evidence123", "report": "Cited findings"}) as retrieve:
                constructor.return_value.responses.create.return_value = response
                agent = OpenAIResponsesJsonAgent(config)
                self.assertEqual(agent.complete("Verify", {"watermark_source": "KGW"}), {"ok": True})
                request = constructor.return_value.responses.create.call_args.kwargs
                self.assertIn("evidence123", request["input"])
                self.assertIn("evidence123", (Path(directory) / "test.json").read_text())
                retrieve.assert_called_once()
                retrieve.reset_mock()
                agent.config["research"]["enabled"] = False
                agent.complete("Verify", {"watermark_source": "KGW"})
                retrieve.assert_not_called()

    def test_cache_feedback_and_private_reasoning(self):
        requests = []
        data = {"status": "completed", "model": "test", "output": [
            {"type": "reasoning", "content": "SECRET_REASONING"},
            {"type": "web_search_call", "status": "completed", "action": {
                "type": "search", "sources": [{"url": "https://arxiv.org/abs/2301.10226"}]}},
            {"type": "message", "content": [{"annotations": [{
                "type": "url_citation", "url": "https://arxiv.org/abs/2301.10226"}]}]},
        ]}
        def create(**request):
            requests.append(request)
            return SimpleNamespace(model_dump=lambda: data, output_text="Cited findings")
        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with TemporaryDirectory() as directory:
            config = {"model": "test", "research": {"cache_dir": directory}}
            payload = {"watermark_source": "KGW code", "iteration": 1,
                       "test_prompts": ["MUST_NOT_BE_SENT"]}
            first = research.research_evidence(client, config, payload)
            self.assertEqual(first, research.research_evidence(client, config, payload))
            self.assertEqual(len(requests), 1)
            self.assertNotIn("MUST_NOT_BE_SENT", requests[0]["input"])
            self.assertNotIn("SECRET_REASONING", next(Path(directory).glob("*.json")).read_text())
            research.research_evidence(client, config, {**payload, "iteration": 2})
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0]["max_tool_calls"], 6)
            self.assertFalse(requests[0]["store"])

    def test_fail_closed_and_reject_monitor(self):
        with TemporaryDirectory() as directory:
            config = {"model": "test", "research": {"cache_dir": directory}}
            client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:
                SimpleNamespace(model_dump=lambda: {"status": "incomplete"})))
            with self.assertRaises(RuntimeError):
                research.research_evidence(client, config, {"watermark_source": "KGW"})
            files = list(Path(directory).glob("*.json"))
            self.assertTrue(files and all(f.name.endswith(".failed.json") for f in files))
            with self.assertRaises(ValueError):
                research.research_evidence(client, config, {"prompt": "monitor input"})

    def test_calls_beyond_budget_are_skipped_not_fatal(self):
        def call(status, kind):
            return {"type": "web_search_call", "status": status, "action": {"type": kind}}
        message = {"type": "message", "content": [{"annotations": [{
            "type": "url_citation", "url": "https://arxiv.org/abs/2301.10226"}]}]}
        def client_for(output):
            data = {"status": "completed", "output": output}
            return SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: SimpleNamespace(
                model_dump=lambda: data, output_text="Cited findings")))
        with TemporaryDirectory() as directory:
            config = {"model": "test", "research": {"cache_dir": directory, "max_tool_calls": 2}}
            record = research.research_evidence(client_for([
                call("completed", "search"), call("completed", "open_page"),
                call("searching", "find_in_page"), message]), config, {"watermark_source": "KGW"})
            self.assertEqual(len(record["web_actions"]), 2)
            self.assertEqual(record["skipped_web_actions"], [{"type": "find_in_page"}])
            # Below the budget, an unfinished call still fails closed.
            with self.assertRaises(RuntimeError):
                research.research_evidence(client_for([
                    call("completed", "search"), call("searching", "open_page"), message]),
                    config, {"watermark_source": "KGW", "iteration": 2})


if __name__ == "__main__":
    unittest.main()
