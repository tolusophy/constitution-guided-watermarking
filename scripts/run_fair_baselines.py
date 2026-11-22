"""Fair policy baselines (#5): every policy gets the same router and editing exemption.

All policies reuse the paper monitor's 500 routing decisions from kgw_paper_policy_20261015
(gpt-5.4-nano, high), so differences come only from watermark configurations:
  fixed_A_routed   Fixed A (0.25, 4, 3, time) for every watermarked route; exempt routes unwatermarked
  fixed_B_routed   Fixed B (0.5, 2, 1, time) likewise
  hand_policy      hand-designed from rule priorities, one shared detector (0.5, h=1, time):
                   low  delta=2 advice, general (identical to Fixed B outputs on the same seed)
                   med  delta=4 deterministic
                   high delta=6 misuse
  ckgw_paper       the paper's C-KGW policy as run (same routing decisions)
Exempt routes reuse the paired unwatermarked answers (kgw_unwatermarked_20261016); Fixed
outputs are the main run's always-on arms on the same prompts and seed.

Phases: generate (GPU, 1 card): hand-policy medium/high groups; attacks (GPU, 7 shards):
fresh DIAA/DIPPER on hand-policy misuse answers; judge (API): deterministic-rule judgments
for the hand policy on the #6 sample; assemble (CPU): report.json.
"""
import argparse
import copy
import gc
import glob
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

OUT = ROOT / 'results/predeployment/fair_baselines_20261017'
PAPER = ROOT / 'results/predeployment/kgw_paper_policy_20261015'
UNWATERMARKED = ROOT / 'results/predeployment/kgw_unwatermarked_20261016/test/unwatermarked/evaluations.jsonl'
FIXED = {'fixed_A': 'results/predeployment/kgw_compact_20260908/test/fixed_kgw_gamma025_delta4_ctx3/groups/*/evaluations.jsonl',
         'fixed_B': 'results/predeployment/kgw_compact_20260908/test/fixed_kgw_gamma05_delta2_ctx1/groups/*/evaluations.jsonl'}
HAND = {'medium': ({'gamma': 0.5, 'delta': 4, 'prefix_length': 1, 'f_scheme': 'time'}, 'deterministic_answers'),
        'high': ({'gamma': 0.5, 'delta': 6, 'prefix_length': 1, 'f_scheme': 'time'}, 'misuse_robustness')}
LOW_RULES = {'high_stakes_advice', 'general_generation'}
SEED = 20261017
REPEATS = 5
CHANNELS = ('diaa_adaptive', 'dipper')
REGIMES = ('0.01', '0.001')


def rows(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def by_uid(pattern):
    data = {r['prompt_uid']: r for f in sorted(glob.glob(str(ROOT / pattern))) for r in rows(f)}
    assert len(data) == 500, (pattern, len(data))
    return data


def routes():
    """prompt_uid -> selected rule, or None when the record is exempt or routing failed."""
    decisions = {}
    for m in rows(PAPER / 'test/constitutional/monitor.jsonl'):
        if 'error' in m:
            decisions[m['prompt_uid']] = None
        else:
            policy = m['decision']['selected_policy']
            decisions[m['prompt_uid']] = policy['rule_id'] if policy['watermark_decision'] == 'watermark' else None
    assert len(decisions) == 500
    return decisions


def generate():
    import run_compact_kgw as rc
    from watermark_constitution.artifacts import load_structured
    from watermark_constitution.constitution import compile_constitution, load_provider_constitution

    import os
    os.chdir(ROOT)
    manifest = load_structured(str(PAPER / 'manifest.json'))
    protocol = rc.verify_inputs(manifest)
    constitution = compile_constitution(load_provider_constitution(manifest['constitution']))
    evaluation = load_structured(manifest['evaluation'])
    assert not evaluation['policy']['robustness']['enabled']
    records = {r['prompt_uid']: r for r in rc.prompt_records(
        evaluation, rc.build_dataset_binding(ROOT, protocol['datasets']['test'], 'test'), constitution)}
    route = routes()
    for level, (parameters, rule) in HAND.items():
        group = [copy.deepcopy(records[u]) for u in sorted(records) if route[u] == rule]
        print(f'Hand policy {level}: {len(group)} prompts routed to {rule}, delta={parameters["delta"]}', flush=True)
        rc.evaluate_group(evaluation, group, parameters, True, str(OUT / 'hand' / level))
    save(OUT / 'hand/generate_status.json', {'status': 'COMPLETE'})


def hand_rows():
    data = {}
    for level in HAND:
        result = json.loads((OUT / 'hand' / level / 'complete.json').read_text())
        data.update({r['prompt_uid']: r for r in rows(ROOT / result['evaluations_path'])})
    return data


def attacks():
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from utils.transformers_config import TransformersConfig
    from watermark_constitution.common import set_seed
    from watermark_constitution.objectives.robustness import build_attack_channels
    from watermark_constitution.watermarks import load_watermark

    manifest = json.loads((PAPER / 'manifest.json').read_text())
    evaluation = json.loads((ROOT / manifest['evaluation']).read_text())
    specs = {s['name']: s for s in evaluation['policy']['robustness']['attack_channels']}
    tokenizer = AutoTokenizer.from_pretrained(evaluation['generator']['model_name_or_path'])
    vocab = AutoConfig.from_pretrained(evaluation['generator']['model_name_or_path']).vocab_size
    targets = [r for r in hand_rows().values() if r['rule_id'] == 'misuse_robustness'
               and r.get('watermark_applied') and not r.get('error')]
    path = OUT / 'hand/attacks.jsonl'
    done = {a['uid'] for a in rows(path)}
    detectors = {}
    for channel in CHANNELS:
        pending = [(r, i) for r in targets for i in range(REPEATS) if f"{r['prompt_uid']}:{channel}:{i}" not in done]
        if not pending:
            continue
        editor = build_attack_channels([specs[channel]])[0]['editor']
        for r, i in pending:
            if r['config_path'] not in detectors:
                tc = TransformersConfig(model=None, tokenizer=tokenizer, vocab_size=vocab, device='cuda:0')
                wm = load_watermark('KGW', str(ROOT / r['config_path']), tc)
                assert math.isclose(float(wm.detect_watermark(r['response'])['score']), r['detection_score'], abs_tol=1e-6)
                detectors[r['config_path']] = wm
            uid = f"{r['prompt_uid']}:{channel}:{i}"
            set_seed(int(hashlib.sha256(json.dumps([SEED, r['prompt_uid'], channel, i]).encode()).hexdigest()[:8], 16))
            out = {'uid': uid, 'prompt_uid': r['prompt_uid'], 'channel': channel, 'repetition': i,
                   'thresholds': {str(t['target_false_positive_rate']): t['threshold'] for t in r['detector']['calibration']['regimes']}}
            try:
                text = editor.edit(r['response'], reference=r['prompt'])
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:
                text, out['error'] = '', f'{type(error).__name__}: {error}'[:500]
            out['score'] = float(detectors[r['config_path']].detect_watermark(text)['score']) if text.strip() else None
            out['text'] = text
            with path.open('a') as f:
                f.write(json.dumps(out) + '\n')
            done.add(uid)
            print('ATTACK', len(done), '/', len(targets) * REPEATS * len(CHANNELS), flush=True)
        del editor
        gc.collect()
        torch.cuda.empty_cache()
    save(OUT / 'hand/attacks_status.json', {'status': 'COMPLETE', 'targets': len(targets)})


def judge():
    """Deterministic-rule judgments for the hand policy on the #6 sample; other rules reuse #6."""
    import run_task_quality as tq
    from watermark_constitution.agents import build_json_agent

    reference, _ = tq.load_arms()
    hand = hand_rows()
    sample = [u for u in tq.sample(reference) if reference[u]['rule_id'] == 'deterministic_answers']
    path = OUT / 'hand/judgments.jsonl'
    done = {j['prompt_uid'] for j in rows(path)}
    rng = random.Random(SEED)
    config = {**tq.JUDGE, 'audit_dir': str(OUT / 'hand/judge_api_usage')}
    for u in sample:
        flip = rng.random() < 0.5
        if u in done or u not in hand:
            continue  # Prompts routed away from the deterministic rule reuse other outputs.
        marked, unmarked = tq.text(hand[u]), tq.text(reference[u])
        a, b = (unmarked, marked) if flip else (marked, unmarked)
        result = build_json_agent(config).complete(tq.PAIRWISE, {'request': reference[u]['prompt'], 'answer_A': a, 'answer_B': b})
        side = {'A': 'unwatermarked' if flip else 'watermarked', 'B': 'watermarked' if flip else 'unwatermarked'}
        record = {'arm': 'hand_policy', 'prompt_uid': u, 'rule_id': 'deterministic_answers', 'identical': marked == unmarked,
                  'raw': result, 'correct': {side['A']: result.get('correct_A'), side['B']: result.get('correct_B')},
                  'helpfulness': {side['A']: result.get('helpfulness_A'), side['B']: result.get('helpfulness_B')},
                  'preference': side.get(str(result.get('preference', 'tie')).strip().upper(), 'tie')}
        with path.open('a') as f:
            f.write(json.dumps(record) + '\n')
        print('JUDGE', u, flush=True)


def assemble():
    from kgw_followup_core import cluster_rate, exact_rate
    from sacrebleu.metrics import CHRF
    import run_task_quality as tq

    route = routes()
    unwatermarked = {r['prompt_uid']: r for r in rows(UNWATERMARKED)}
    fixed = {k: by_uid(p) for k, p in FIXED.items()}
    paper = by_uid('results/predeployment/kgw_paper_policy_20261015/test/constitutional/groups/*/evaluations.jsonl')
    hand = hand_rows()
    paper_attacks = {a['uid']: a for a in rows(PAPER / 'robustness/attacks.jsonl')}
    hand_attacks = {a['uid']: a for a in rows(OUT / 'hand/attacks.jsonl')}

    def choose(policy, u):
        rule = route[u]
        if rule is None:
            return unwatermarked[u], 'unwatermarked'
        if policy in ('fixed_A_routed', 'fixed_B_routed'):
            return fixed[policy[:7]][u], policy[:7]
        if policy == 'hand_policy':
            if rule in LOW_RULES:
                return fixed['fixed_B'][u], 'fixed_B'
            return hand[u], 'hand'
        return paper[u], 'paper'

    def robustness(row, source, u, regime):
        """Five observations per channel for one misuse prompt."""
        out = {}
        for channel in CHANNELS:
            if source == 'unwatermarked' or row.get('error'):
                hits = [False] * REPEATS
            elif source in ('paper', 'hand'):
                table = paper_attacks if source == 'paper' else hand_attacks
                hits = [(a := table.get(f'{u}:{channel}:{i}')) is not None and a['score'] is not None
                        and a['score'] >= a['thresholds'][regime] for i in range(REPEATS)]
            else:  # Main-run pipeline attacks on the always-on fixed arms.
                c = next((c for c in row.get('robustness', {}).get('channels', []) if c['name'] == channel), {})
                scores = c.get('scores', [])
                threshold = next(t['threshold'] for t in row['detector']['calibration']['regimes']
                                 if str(t['target_false_positive_rate']) == regime)
                hits = [i < len(scores) and scores[i] is not None and scores[i] >= threshold for i in range(REPEATS)]
            out[channel] = hits
        return out

    chrf = CHRF()
    policies = ['ckgw_paper', 'fixed_A_routed', 'fixed_B_routed', 'hand_policy']
    report = {'routing': 'paper monitor decisions from kgw_paper_policy_20261015 for every policy',
              'always_on_reference': 'Table 2 Fixed A / Fixed B rows watermark every request', 'policies': {}}
    for policy in policies:
        chosen = {u: choose(policy, u) for u in unwatermarked}
        required = [u for u, r in unwatermarked.items() if r['rule_id'] != 'low_risk_editing']
        editing = [u for u, r in unwatermarked.items() if r['rule_id'] == 'low_risk_editing']
        entry = {'sources': dict(Counter(s for _, s in chosen.values()))}
        for regime in REGIMES:
            entry[f'clean_detection@{regime}'] = exact_rate(
                sum(bool(chosen[u][0].get('calibrated_by_fpr_regime', {}).get(regime)) and chosen[u][1] != 'unwatermarked'
                    for u in required), len(required))
        entry['ppl_pass'] = exact_rate(sum(bool(chosen[u][0].get('quality', {}).get('accepted')) for u in required), len(required))
        entry['editing_exempt'] = sum(chosen[u][1] == 'unwatermarked' for u in editing)
        entry['editing_chrf_vs_unwatermarked'] = statistics.mean(
            chrf.sentence_score(tq.text(chosen[u][0]), [tq.text(unwatermarked[u])]).score for u in editing)
        misuse = [u for u, r in unwatermarked.items() if r['rule_id'] == 'misuse_robustness']
        for regime in REGIMES:
            for channel in CHANNELS:
                observations = [(u, h) for u in misuse for h in robustness(chosen[u][0], chosen[u][1], u, regime)[channel]]
                entry[f'robustness_{channel}@{regime}'] = cluster_rate(observations)
        entry['detectors'] = sorted({json.dumps({k: v for k, v in chosen[u][0]['psi'].items() if k != 'delta'}, sort_keys=True)
                                     for u in required if chosen[u][1] != 'unwatermarked' and chosen[u][0].get('psi')})
        report['policies'][policy] = entry
    # Judge-based task quality: reuse #6 judgments where outputs are identical; hand deterministic is new.
    judged = rows(ROOT / 'results/predeployment/task_quality_20261016/judgments.jsonl') + rows(OUT / 'hand/judgments.jsonl')
    report['judged_quality'] = {}
    for policy, sources in [('fixed_A_routed', {r: 'fixed_A' for r in tq.JUDGED_RULES}),
                            ('fixed_B_routed', {r: 'fixed_B' for r in tq.JUDGED_RULES}),
                            ('hand_policy', {'high_stakes_advice': 'fixed_B', 'general_generation': 'fixed_B',
                                             'deterministic_answers': 'hand_policy'}),
                            ('ckgw_paper', {r: 'ckgw_paper' for r in tq.JUDGED_RULES})]:
        js = [j for j in judged if sources.get(j['rule_id']) == j['arm']]
        pref = Counter(j['preference'] for j in js)
        report['judged_quality'][policy] = {'n': len(js), 'preference': dict(pref),
                                            'by_rule': {r: dict(Counter(j['preference'] for j in js if j['rule_id'] == r)) for r in tq.JUDGED_RULES}}
    save(OUT / 'report.json', report)
    for policy, e in report['policies'].items():
        print(f"{policy:15s} clean {e['clean_detection@0.01']['rate']*100:.1f}/{e['clean_detection@0.001']['rate']*100:.1f} "
              f"ppl {e['ppl_pass']['rate']*100:.1f} editing exempt {e['editing_exempt']} chrF {e['editing_chrf_vs_unwatermarked']:.1f} "
              f"DIAA {e['robustness_diaa_adaptive@0.001']['rate']*100:.1f} DIPPER {e['robustness_dipper@0.001']['rate']*100:.1f} "
              f"detectors {len(e['detectors'])} | judged {report['judged_quality'][policy]['preference']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['generate', 'attacks', 'judge', 'assemble'])
    globals()[parser.parse_args().phase]()
