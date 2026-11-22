# Offline research for watermark verification

The OpenAI Responses verification adapter supports bounded agentic web research.
Enable it in `verification_agent` (not the deployment monitor):

A complete adapter example is at
`config/experiments/verification_agent.web_research.json`. Use its contents as
the `verification_agent` object in a new constitution and give the run its own
audit/cache directories. Keep the deployment monitor at `gpt-5.4-nano` with high
reasoning. The existing paper experiment remains frozen and cancelled.

```json
"research": {
  "enabled": true,
  "cache_dir": "results/YOUR_NEW_RUN/research",
  "max_tool_calls": 6,
  "max_output_tokens": 16384,
  "allowed_domains": ["arxiv.org", "proceedings.mlr.press", "openreview.net", "aclanthology.org", "github.com"]
}
```

The research request uses the configured verification model and reasoning effort.
It can search and open sources within a hosted-tool budget, then supplies a cited
evidence report to the existing JSON proposal/review request. The tool budget is
per research request; proposals and incumbent reviews can each request research.
The existing iteration budget still controls reference evaluations.

Code, rule objectives, legal domains, and reference feedback supply the context.
Prioritize primary literature; retrieved material is untrusted evidence. Required
code citations and deterministic configuration checks remain in place. Paper files
are optional: omit `paper_paths` in a new protocol to study retrieval without a
preselected paper. Do not edit an existing frozen experiment to change its context.

Cache identity covers context, research instructions, model, endpoint, and tool
settings. Identical requests reuse evidence; changed feedback triggers new research.
Artifacts contain the report, citation annotations, tool actions/source URLs,
retrieval timestamp, model, and token usage. Hidden reasoning is neither stored
nor replayed. The cache preserves the report and source metadata, not full webpage
snapshots. Web queries are instructed to use public scientific concepts only.
Proposal/review audit records link the evidence by its request hash.

Incomplete research (status and reason are written to `<hash>.failed.json`), missing citations, unsupported tool/model combinations, and
API errors stop the request without silently switching models. This is bounded
agentic web research, not integration with the separate ChatGPT Deep Research product.
Use a fresh run to compare it with code-only or supplied-paper agents. Search has
additional API costs. No new GPU experiment is started by enabling this code alone.
