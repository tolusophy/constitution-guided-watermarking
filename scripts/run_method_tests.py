"""Test pass for a method's selected per-rule configurations, with shared routing.

Every method reuses the paper monitor's 500 routing decisions from kgw_paper_policy_20261015
(as in #5), so test differences come only from configurations. Generation, perplexity,
repetition-aware detection, paraphrase attacks (misuse-rule prompts), and the judged
task-quality comparison against the paired unwatermarked answer all run in one single-card
job using C-KGW v2's evaluation config. Exempt routes reuse the unwatermarked answers.

  --method NAME --selected PATH   PATH: optimizer selected.json, or a policy.json
"""
import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

RUN = ROOT / 'results/predeployment/kgw_ckgw_v2_20261022'
ROUTES = ROOT / 'results/predeployment/kgw_paper_policy_20261015/test/constitutional/monitor.jsonl'
UNWATERMARKED = ROOT / 'results/predeployment/kgw_unwatermarked_20261016/test/unwatermarked/evaluations.jsonl'
REPEATS = 5


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def selected_parameters(path):
    data = json.loads(Path(path).read_text())
    if 'rule_policies' in data:
        return {p['rule_id']: p['parameters'] for p in data['rule_policies'] if p['watermark_decision'] == 'watermark'}
    return data['parameters']


def main():
    from kgw_followup_core import cluster_rate, exact_rate
    from run_compact_kgw import build_dataset_binding, evaluate_group, prompt_records, verify_inputs
    from watermark_constitution.artifacts import load_structured, save_json
    from watermark_constitution.constitution import compile_constitution, load_provider_constitution

    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True)
    parser.add_argument('--selected', required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    out = ROOT / f'results/predeployment/method_tests_20261022/{args.method}'
    params = selected_parameters(args.selected)
    manifest = load_structured(str(RUN / 'manifest.json'))
    protocol = verify_inputs(manifest)
    constitution = compile_constitution(load_provider_constitution(manifest['constitution']))
    evaluation = load_structured(manifest['evaluation'])
    records = {r['prompt_uid']: r for r in prompt_records(
        evaluation, build_dataset_binding(str(ROOT), protocol['datasets']['test'], 'test'), constitution)}
    assert len(records) == 500
    route = {}
    for m in rows(ROUTES):
        policy = None if 'error' in m else m['decision']['selected_policy']
        route[m['prompt_uid']] = policy['rule_id'] if policy and policy['watermark_decision'] == 'watermark' else None
    groups = defaultdict(list)
    for uid in sorted(records):
        if route[uid] is not None:
            groups[route[uid]].append(copy.deepcopy(records[uid]))
    generated = {}
    for rule_id in sorted(groups, key=lambda r: r != 'misuse_robustness'):  # Misuse first: attacks take longest.
        print(f'TEST {args.method}: {len(groups[rule_id])} prompts routed to {rule_id}, params {params[rule_id]}', flush=True)
        result = evaluate_group(evaluation, groups[rule_id], params[rule_id], True, str(out / 'groups' / rule_id))
        generated.update({r['prompt_uid']: r for r in rows(ROOT / result['evaluations_path'])})
    unwatermarked = {r['prompt_uid']: r for r in rows(UNWATERMARKED)}
    for uid, r in route.items():
        if r is None:
            generated[uid] = unwatermarked[uid]
    assert len(generated) == 500
    required = [g for g in generated.values() if g['rule_id'] != 'low_risk_editing']
    misuse = [g for g in generated.values() if g['rule_id'] == 'misuse_robustness']
    judged = [g for g in required if g.get('task_quality') is not None]
    summary = {'method': args.method, 'parameters': params, 'routing': 'paper monitor decisions (shared)',
               'clean_detection': {a: exact_rate(sum(bool(g.get('calibrated_by_fpr_regime', {}).get(a)) and g.get('watermark_applied')
                                                     for g in required), len(required)) for a in ('0.01', '0.001')},
               'ppl_pass': exact_rate(sum(bool(g.get('quality', {}).get('accepted')) for g in required), len(required)),
               'task_not_worse': exact_rate(sum(bool(g['task_quality'].get('not_worse')) for g in judged), len(judged)),
               'task_not_worse_by_rule': {r: exact_rate(sum(bool(g['task_quality'].get('not_worse')) for g in judged if g['rule_id'] == r),
                                                        sum(g['rule_id'] == r for g in judged))
                                          for r in sorted({g['rule_id'] for g in judged})},
               'editing_exempt': sum(not g.get('watermark_applied') for g in generated.values() if g['rule_id'] == 'low_risk_editing'),
               'errors': sum('error' in g for g in generated.values()), 'robustness': {}}
    for regime in ('0.01', '0.001'):
        for channel in ('diaa_adaptive', 'dipper'):
            observations = []
            for g in misuse:
                c = next((c for c in g.get('robustness', {}).get('channels', []) if c['name'] == channel), {})
                hits = c.get('calibrated_by_fpr_regime', {}).get(regime) if c else None
                if hits is None:
                    scores = c.get('scores', [])
                    threshold = next((t['threshold'] for t in g.get('detector', {}).get('calibration', {}).get('regimes', [])
                                      if str(t['target_false_positive_rate']) == regime), None)
                    hits = [threshold is not None and i < len(scores) and scores[i] is not None and scores[i] >= threshold
                            for i in range(REPEATS)]
                observations += [(g['prompt_uid'], bool(h)) for h in (list(hits) + [False] * REPEATS)[:REPEATS]]
            summary['robustness'][f'{channel}@{regime}'] = cluster_rate(observations)
    save_json(str(out / 'summary.json'), summary)
    print(json.dumps({k: (v['rate'] if isinstance(v, dict) and 'rate' in v else v) for k, v in summary.items()
                      if k in ('clean_detection', 'ppl_pass', 'task_not_worse', 'editing_exempt', 'errors')}, default=str))


if __name__ == '__main__':
    main()
