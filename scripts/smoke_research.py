"""Small live capability check; does not run generation or evaluation."""
import json
from pathlib import Path
from openai import OpenAI
from watermark_constitution.research import research_evidence

root = Path(__file__).resolve().parents[1]
constitution = json.loads((root / "config/experiments/kgw_paper_context_20261005/constitution.json").read_text())
config = dict(constitution["verification_agent"])
config["research"] = {
    "enabled": True, "max_tool_calls": 6, "max_output_tokens": 4096,
    "cache_dir": str(root / "results/research_smoke_20261005"),
    "allowed_domains": ["arxiv.org", "proceedings.mlr.press"],
}
evidence = research_evidence(OpenAI(timeout=180, max_retries=0), config, {
    "watermark_source": "KGW: Kirchenbauer et al., A Watermark for Large Language Models (2023).",
    "unresolved_rules": [{"instruction": "Find the original paper and summarize one assumption governing detection. Keep the report under 200 words."}],
})
print(json.dumps({"model": evidence["model"], "citation_count": len(evidence["citations"]),
                  "web_actions": len(evidence["web_actions"]), "request_hash": evidence["request_hash"]}))
