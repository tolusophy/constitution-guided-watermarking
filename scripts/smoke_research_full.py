"""Live check of the research step on a real first-iteration proposal payload.

Rebuilds the payload that propose_iteration sends for a saved run state, then
issues only the research request. No generation, evaluation, or state change.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from watermark_constitution.predeployment.workflow import propose_iteration  # noqa: E402
from watermark_constitution.research import research_evidence  # noqa: E402


class _Capture:
    def complete(self, system, payload):
        raise _Captured(payload)


class _Captured(Exception):
    def __init__(self, payload):
        self.payload = payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="results/predeployment/kgw_web_research_20261005")
    parser.add_argument("--constitution", default="config/experiments/kgw_web_research_20261005/constitution.json")
    parser.add_argument("--max-output-tokens", type=int, required=True)
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args()

    state = json.loads((ROOT / args.run / "state.json").read_text())
    try:
        propose_iteration(copy.deepcopy(state), _Capture())
        raise SystemExit("propose_iteration did not call the agent")
    except _Captured as captured:
        payload = captured.payload

    config = copy.deepcopy(json.loads((ROOT / args.constitution).read_text())["verification_agent"])
    config["research"].update(max_output_tokens=args.max_output_tokens, cache_dir=str(ROOT / args.cache_dir))
    print(json.dumps({"payload_chars": len(json.dumps(payload)), "max_output_tokens": args.max_output_tokens}))
    evidence = research_evidence(OpenAI(timeout=900, max_retries=0), config, payload)
    print(json.dumps({
        "status": "completed", "citations": len(evidence["citations"]),
        "web_actions": len(evidence["web_actions"]), "usage": evidence["usage"],
        "report_chars": len(evidence["report"]), "request_hash": evidence["request_hash"],
    }, indent=1))


if __name__ == "__main__":
    main()
