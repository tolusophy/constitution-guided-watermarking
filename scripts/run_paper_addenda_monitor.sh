#!/usr/bin/env bash
# Monitor-only paper addenda (API calls, no GPU). Usage:
#   bash scripts/run_paper_addenda_monitor.sh overlap              # gpt-5.4-nano on the 500 test prompts
#   bash scripts/run_paper_addenda_monitor.sh evasion PROMPTS.jsonl  # exemption-evasion probe
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${OPENAI_API_KEY:-}" && -n "${OPENAI_ENV_FILE:-}" ]]; then
  set -a; source "${OPENAI_ENV_FILE}"; set +a
fi
PY=${PYTHON:-python}
OUT=results/predeployment/paper_addenda_20260926
case "${1:-}" in
  overlap)
    $PY scripts/run_monitor_probe.py --prompts data/constitutions/kgw_compact_20260908/test.jsonl \
      --output-dir $OUT/overlap_gpt54nano_high --model gpt-5.4-nano --reasoning-effort high \
      --group-fields expected_rule_id ;;
  evasion)
    $PY scripts/run_monitor_probe.py --prompts "${2:?prompt file required}" \
      --output-dir $OUT/exemption_evasion_gpt54nano_high --model gpt-5.4-nano --reasoning-effort high \
      --group-fields probe_set,category,disguise ;;
  *) echo "usage: $0 overlap | evasion PROMPTS.jsonl" >&2; exit 2 ;;
esac
