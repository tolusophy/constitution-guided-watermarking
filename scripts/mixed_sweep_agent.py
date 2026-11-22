#!/usr/bin/env python3
"""Mixed framework on Qwen3-1.7B (2026-11-20): search measures, the verification agent selects.

The hyperparameter sweeps (sweep_1b.py: KGW, Unigram, SynthID) measured detection, DIAA robustness and
quality for every configuration on the 100 general-generation TEST prompts of rebuttal_1b_20261109. To use
them as search evidence without test leakage, half of those prompts become a new reference split, and the
final test is everything else:

  split                 seeded 50/50 split of the 100 general-generation test prompts -> mixed_sweep/split.json
                        reference: the 50 prompts whose sweep measurements the agent sees
                        final test: the other 450 test prompts (350 non-editing), for every policy
  evidence              sweep metrics of every configuration inside the protocol's legal parameter domains,
                        recomputed on the 50 reference prompts -> mixed_sweep/evidence.json
  select --seed K       the constitution's verification agent (gpt-5.4-mini) reads the rule contracts and the
                        measured table and picks one measured configuration per watermarked rule; it cannot
                        propose new ones -> mixed_sweep_sK/policy.json (test with rebuttal_suite.py test
                        --policy agent_mixed_sweep_sK)
  heldout               every policy of the main table and the mixed policies, scored on the final test only
                        -> mixed_sweep/heldout_summary.json

Never feeds test outcomes back into selection: selection reads only evidence.json.
"""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import rebuttal_suite as rs  # noqa: E402  (REBUTTAL_SUITE=rebuttal_1b_20261109)
import sweep_1b  # noqa: E402

MIX = rs.SUITE / 'mixed_sweep'
SPLIT_SEED = 20261120
REGIMES = ('0.01', '0.001')
MAIN_TABLE = ['fixed_A', 'fixed_B', 'unigram_default', 'synthid_default', 'hand', 'opt_heuristic_s1',
              *[f'opt_random_s{k}' for k in (1, 2, 3)], *[f'opt_bayesian_s{k}' for k in (1, 2, 3)],
              *[f'agent_agent_kgw_s{k}' for k in (1, 2, 3)], *[f'agent_agent_multi_s{k}' for k in (1, 2, 3)],
              *[f'agent_mixed_sweep_s{k}' for k in (1, 2, 3)]]

SYSTEM_PROMPT = """You are the provider's watermark verification agent. A search has already measured a set of
watermark configurations on reference prompts. For every watermarked rule of the provider constitution, select
exactly one of the measured configurations. You cannot propose or modify configurations.

Ground every choice in the rule text, its active gates and thresholds, its objective priority, and the measured
numbers. Configurations that fail a gate the rule requires should only be chosen when no measured configuration
passes it, and then the choice must follow the rule's objective priority. Account for what was not measured
(listed in measurement_protocol.not_measured) and for sampling error on 50 prompts. Return only JSON that follows
required_response_schema."""


def rows(path):
    return rs.rows(path)


# ---------- split ----------

def general_test_uids():
    labels = {r['prompt_uid']: r['rule_id'] for r in rows(rs.BASE / 'unwatermarked/test/evaluations.jsonl')}
    assert len(labels) == 500
    return sorted(u for u, rule in labels.items() if rule == 'general_generation'), labels


def split():
    path = MIX / 'split.json'
    if path.exists():
        print('split exists:', path)
        return
    uids, labels = general_test_uids()
    assert len(uids) == 100
    shuffled = list(uids)
    random.Random(SPLIT_SEED).shuffle(shuffled)
    reference = sorted(shuffled[:50])
    final = sorted(u for u in labels if u not in set(reference))
    MIX.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'seed': SPLIT_SEED, 'reference_uids': reference, 'final_test_uids': final,
                                'note': 'reference: 50 of the 100 general-generation test prompts (sweep evidence); '
                                        'final test: the other 450 test prompts'}, indent=1))
    print('reference', len(reference), 'final test', len(final))


def load_split():
    s = json.loads((MIX / 'split.json').read_text())
    return set(s['reference_uids']), set(s['final_test_uids'])


# ---------- evidence ----------

def legal(algorithm, p, spaces):
    from watermark_constitution.predeployment.workflow import validate_parameters
    if 'keys' in p:  # SynthID depth is not a searchable parameter of the protocol
        return False
    try:
        return validate_parameters(copy.deepcopy(p), spaces[algorithm], algorithm=algorithm) == p
    except (ValueError, TypeError):
        return False


def evidence():
    reference, _ = load_split()
    _, protocol, _, _ = rs.load()
    spaces = protocol['parameter_spaces']
    unmarked = {r['prompt_uid']: r for r in rows(rs.BASE / 'unwatermarked/test/evaluations.jsonl')}
    table, skipped = [], []
    for algorithm in ('KGW', 'Unigram', 'SynthID'):
        sweep_1b.ALGO, sweep_1b.OUT = algorithm, ROOT / 'results/predeployment' / sweep_1b.OUTS[algorithm]
        edges, thr = sweep_1b.thresholds()
        for p in sweep_1b.configs():
            if not legal(algorithm, p, spaces):
                skipped.append(f'{algorithm}:{sweep_1b.cid(p)}')
                continue
            m = sweep_1b.config_metrics(p, thr, edges, unmarked, uids=reference)
            table.append({'config_id': f'{algorithm}:{m["config"]}', 'algorithm': algorithm, 'parameters': p, 'metrics': m})
    out = {'reference_prompts': len(reference), 'configurations': table, 'outside_legal_domains': skipped,
           'sources': {a: sweep_1b.OUTS[a] for a in sweep_1b.OUTS}}
    (MIX / 'evidence.json').write_text(json.dumps(out, indent=1))
    print(len(table), 'measured configurations inside the legal domains;', len(skipped), 'outside:', ', '.join(skipped))


def agent_table():
    """The measured table exactly as the agent sees it (percentages, rounded)."""
    ev = json.loads((MIX / 'evidence.json').read_text())
    out = []
    for c in ev['configurations']:
        m = c['metrics']
        out.append({'config_id': c['config_id'], 'algorithm': c['algorithm'], 'parameters': c['parameters'],
                    'detection_rate_at_0.1pct_fpr': round(100 * m['detection@0.001'], 1),
                    'detection_rate_at_1pct_fpr': round(100 * m['detection@0.01'], 1),
                    'empirical_fpr_at_0.1pct_target': round(100 * m['null_fpr_heldout@0.001'], 2),
                    'empirical_fpr_at_1pct_target': round(100 * m['null_fpr_heldout@0.01'], 2),
                    'diaa_robustness_at_0.1pct_fpr': round(100 * m['diaa@0.001'], 1),
                    'diaa_robustness_at_1pct_fpr': round(100 * m['diaa@0.01'], 1),
                    'quality_pass_rate': round(100 * m['ppl_pass'], 1),
                    'median_perplexity': round(m['median_ppl'], 2),
                    'repetitive_answers': round(100 * m['repetitive'], 1)})
    return out, ev


# ---------- selection ----------

def select(seed):
    from watermark_constitution.agents import build_json_agent
    from watermark_constitution.artifacts import save_json, utc_now
    from watermark_constitution.predeployment.workflow import _complete_with_repair, initialize_workflow
    out_dir = rs.SUITE / f'mixed_sweep_s{seed}'
    if (out_dir / 'policy.json').exists():
        print('policy exists:', out_dir / 'policy.json')
        return
    rc, protocol, constitution, _ = rs.load()
    state = initialize_workflow(str(ROOT), constitution, protocol)
    table, ev = agent_table()
    by_id = {c['config_id']: c for c in ev['configurations']}
    unmarked_ppl = ev['configurations'][0]['metrics']['median_ppl_unwatermarked']
    watermarked = [r for r, s in state['rules'].items() if s['rule']['watermark_decision'] == 'watermark']
    required = {r: [g for g in state['rules'][r]['rule']['active_gates'] if g != 'detector_fpr_regimes'] for r in watermarked}
    payload = {
        'task': 'Select one measured configuration for every watermarked rule.',
        'provider_constitution': state['constitution']['provider'],
        'watermarked_rules': [{k: state['rules'][r]['rule'][k] for k in
                               ('rule_id', 'rule_text', 'active_gates', 'gate_thresholds', 'objective_priority',
                                'active_objectives')} for r in watermarked],
        'measurement_protocol': {
            'serving_model': 'Qwen3-1.7B, the deployment model; same decoding and per-prompt seeds for every configuration',
            'prompts': f'{ev["reference_prompts"]} general-generation reference prompts, the same for every configuration; '
                       'no prompts of the other rules were measured',
            'detection': 'share of watermarked answers detected; thresholds set per answer-length bin on 5,000 fresh '
                         'unwatermarked C4 texts at the 0.1% and 1% FPR targets',
            'empirical_fpr': 'false positive rate of those thresholds on 5,000 other fresh unwatermarked texts',
            'robustness': 'share of answers still detected after one DIAA paraphrase (a learned watermark-removal '
                          'paraphraser trained against KGW); the constitution robustness gate also uses DIPPER',
            'quality_pass_rate': 'share of answers with perplexity at most 18.25 under Qwen2.5-7B-Instruct (the '
                                 'quality gate measure)',
            'median_perplexity': f'unwatermarked answers to the same prompts: {unmarked_ppl:.2f}',
            'repetitive_answers': 'share of answers in which over 30% of word trigrams repeat (repetition loops; '
                                  'perplexity rewards them, so a low perplexity with many loops is not good quality)',
            'not_measured': ['task_accuracy (LLM-judged task quality against the unwatermarked answer)',
                             'DIPPER robustness', 'prompts of rules other than general generation'],
            'sampling_error': 'with 50 prompts, a 95% interval on a rate is about plus or minus 14 points near 50%',
        },
        'measured_configurations': table,
        'required_response_schema': {'selections': [{
            'rule_id': 'one of watermarked_rules, each exactly once',
            'config_id': 'one config_id of measured_configurations',
            'gate_priority': 'every active gate of the rule except detector_fpr_regimes, exactly once, most important first',
            'gate_assessment': {'every gate in gate_priority': 'measured value against threshold, or why it is unmeasured'},
            'alternatives_considered': ['config_id with the reason it lost'],
            'reasoning': 'rule- and evidence-grounded rationale',
        }]},
    }

    def validate(raw):
        sel = raw.get('selections')
        if not isinstance(sel, list):
            raise ValueError('selections must be a list')
        ids = [s.get('rule_id') for s in sel]
        if sorted(ids) != sorted(watermarked):
            raise ValueError(f'selections must cover each watermarked rule exactly once: {sorted(watermarked)}; got {ids}')
        for s in sel:
            if s.get('config_id') not in by_id:
                raise ValueError(f"unknown config_id {s.get('config_id')!r} for {s['rule_id']}; choose a measured config_id")
            if sorted(s.get('gate_priority') or []) != sorted(required[s['rule_id']]):
                raise ValueError(f"gate_priority of {s['rule_id']} must list exactly {required[s['rule_id']]}")
            if not str(s.get('reasoning', '')).strip():
                raise ValueError(f"reasoning of {s['rule_id']} is empty")
        return sel

    config = dict(constitution.provider.verification_agent)
    config.update(audit_dir=str((out_dir / 'verification_audit').relative_to(ROOT)),
                  prompt_cache_key=f'rebuttal_1b_20261109/mixed_sweep_s{seed}')
    config.pop('cache_prefix_keys', None)
    agent = build_json_agent(config)
    selections, repairs = _complete_with_repair(agent, SYSTEM_PROMPT, payload, validate)
    policies = []
    for r, s in state['rules'].items():
        if s['rule']['watermark_decision'] != 'watermark':
            policies.append({'rule_id': r, 'watermark_decision': s['rule']['watermark_decision']})
            continue
        choice = next(x for x in selections if x['rule_id'] == r)
        c = by_id[choice['config_id']]
        policies.append({'rule_id': r, 'watermark_decision': 'watermark', 'algorithm': c['algorithm'],
                         'parameters': c['parameters'], 'config_id': c['config_id'], 'selection': choice})
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(str(out_dir / 'agent_request.json'), {'system': SYSTEM_PROMPT, 'payload': payload})
    save_json(str(out_dir / 'policy.json'), {'method': 'mixed: sweep measurements + verification-agent selection',
                                             'seed': seed, 'agent_model': config.get('model'), 'repairs': repairs,
                                             'evidence': str((MIX / 'evidence.json').relative_to(ROOT)),
                                             'rule_policies': policies, 'frozen_at': utc_now()})
    for p in policies:
        print(p['rule_id'], p.get('config_id', p['watermark_decision']))


# ---------- held-out scoring ----------

def heldout_metrics(name, final):
    from kgw_followup_core import cluster_rate, exact_rate
    generated = {}
    for path in (rs.SUITE / 'tests' / name).glob('*/*/complete.json'):
        for r in rows(ROOT / json.loads(path.read_text())['evaluations_path']):
            generated[r['prompt_uid']] = r
    unmarked = {r['prompt_uid']: r for r in rows(rs.BASE / 'unwatermarked/test/evaluations.jsonl')}
    for uid, rule in rs.routes().items():
        if rule is None:
            generated[uid] = unmarked[uid]
    if len(generated) != 500:
        return None
    generated = {u: g for u, g in generated.items() if u in final}
    required = [g for g in generated.values() if g['rule_id'] != 'low_risk_editing']
    misuse = [g for g in generated.values() if g['rule_id'] == 'misuse_robustness']
    judged = [g for g in required if g.get('task_quality') is not None]
    out = {'policy': name, 'prompts': len(generated), 'required': len(required),
           'clean_detection': {a: exact_rate(sum(bool(g.get('calibrated_by_fpr_regime', {}).get(a)) and
                                                 bool(g.get('watermark_applied')) for g in required), len(required))
                               for a in REGIMES},
           'clean_detection_by_rule': {r: exact_rate(sum(bool(g.get('calibrated_by_fpr_regime', {}).get('0.001'))
                                                         for g in required if g['rule_id'] == r),
                                                     sum(g['rule_id'] == r for g in required)) for r in rs.WATERMARKED_RULES},
           'ppl_pass': exact_rate(sum(bool(g.get('quality', {}).get('accepted')) for g in required), len(required)),
           'task_not_worse': exact_rate(sum(bool(g['task_quality'].get('not_worse')) for g in judged), len(judged)),
           'errors': sum('error' in g for g in generated.values()), 'robustness': {}}
    for regime in REGIMES:  # misuse prompts are all in the final test, so robustness matches the full-test summary
        for channel in ('diaa_adaptive', 'dipper'):
            obs = []
            for g in misuse:
                c = next((c for c in g.get('robustness', {}).get('channels', []) if c['name'] == channel), {})
                thr = next((t['threshold'] for t in g.get('detector', {}).get('calibration', {}).get('regimes', [])
                            if str(t['target_false_positive_rate']) == regime), None)
                scores = c.get('scores', [])
                low = g.get('detector', {}).get('calibration', {}).get('score_direction') == 'low'
                hits = [thr is not None and i < len(scores) and scores[i] is not None and
                        (scores[i] <= thr if low else scores[i] >= thr) for i in range(5)]
                obs += [(g['prompt_uid'], h) for h in hits]
            out['robustness'][f'{channel}@{regime}'] = cluster_rate(obs)
    return out


def heldout():
    _, final = load_split()
    report, missing = [], []
    for name in MAIN_TABLE:
        m = heldout_metrics(name, final)
        (report.append(m) if m else missing.append(name))
    (MIX / 'heldout_summary.json').write_text(json.dumps({'final_test_prompts': len(final), 'policies': report,
                                                          'missing': missing}, indent=1))
    pct = lambda x: 100 * (x['rate'] or 0)  # noqa: E731
    print(f"{'policy':28s} det@0.1%  ppl  task  DIAA  DIPPER  (final test: {len(final)} prompts)")
    for m in report:
        print(f"{m['policy']:28s} {pct(m['clean_detection']['0.001']):6.1f} {pct(m['ppl_pass']):5.1f} "
              f"{pct(m['task_not_worse']):5.1f} {pct(m['robustness']['diaa_adaptive@0.001']):5.1f} "
              f"{pct(m['robustness']['dipper@0.001']):6.1f}  "
              + ' '.join(f"{r[:4]} {pct(v):.0f}" for r, v in m['clean_detection_by_rule'].items()))
    print('missing:', missing)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['split', 'evidence', 'select', 'heldout'])
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    {'split': split, 'evidence': evidence, 'heldout': heldout}.get(a.phase, lambda: select(a.seed))()
