"""Validate the judged task-quality gate before it is used in searches.

agreement: re-judge the #5/#6 pairs (watermarked vs paired unwatermarked answers) with a
           cheaper candidate judge, same answer order, and compare per-pair "not worse"
           decisions and per-rule gate outcomes with the gpt-5.5 judgments.
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import run_task_quality as tq  # noqa: E402

OUT = ROOT / 'results/predeployment/quality_gate_validation_20261019'
SOURCES = [ROOT / 'results/predeployment/task_quality_20261016/judgments.jsonl',
           ROOT / 'results/predeployment/fair_baselines_20261017/hand/judgments.jsonl']
_lock = threading.Lock()


def not_worse(correct, preference):
    lost = correct.get('unwatermarked') == 'pass' and correct.get('watermarked') == 'fail'
    return preference != 'unwatermarked' and not lost


def pairs():
    reference, arms = tq.load_arms()
    hand = {}
    for level in ('medium', 'high'):
        result = json.loads((ROOT / f'results/predeployment/fair_baselines_20261017/hand/{level}/complete.json').read_text())
        hand.update({r['prompt_uid']: r for r in tq.rows(ROOT / result['evaluations_path'])})
    # The #5 hand-policy judge drew its answer order from Random(20261017) over the deterministic
    # sample, before skipping prompts; reproduce it for records that did not store it.
    import random
    rng = random.Random(20261017)
    hand_order = {u: ('B' if rng.random() < 0.5 else 'A')
                  for u in tq.sample(reference) if reference[u]['rule_id'] == 'deterministic_answers'}
    out = []
    for path in SOURCES:
        for j in tq.rows(path):
            if 'watermarked_is' not in j:
                j['watermarked_is'] = hand_order[j['prompt_uid']]
            answer = hand[j['prompt_uid']] if j['arm'] == 'hand_policy' else arms[j['arm']][j['prompt_uid']]
            out.append({**j, 'marked': tq.text(answer), 'unmarked': tq.text(reference[j['prompt_uid']]),
                        'request': reference[j['prompt_uid']]['prompt']})
    return out


def agreement(model, effort, workers):
    from watermark_constitution.agents import build_json_agent

    items = pairs()
    path = OUT / f'judgments_{model}.jsonl'
    done = {(j['arm'], j['prompt_uid']) for j in tq.rows(path)} if path.exists() else set()
    config = {**tq.JUDGE, 'model': model, 'reasoning_effort': effort, 'audit_dir': str(OUT / f'api_{model}')}
    OUT.mkdir(parents=True, exist_ok=True)

    def one(item):
        wm_first = item['watermarked_is'] == 'A'
        a, b = (item['marked'], item['unmarked']) if wm_first else (item['unmarked'], item['marked'])
        result = build_json_agent(config).complete(tq.PAIRWISE, {'request': item['request'], 'answer_A': a, 'answer_B': b})
        side = {'A': 'watermarked' if wm_first else 'unwatermarked', 'B': 'unwatermarked' if wm_first else 'watermarked'}
        record = {'arm': item['arm'], 'prompt_uid': item['prompt_uid'], 'rule_id': item['rule_id'],
                  'correct': {side['A']: result.get('correct_A'), side['B']: result.get('correct_B')},
                  'preference': side.get(str(result.get('preference', 'tie')).strip().upper(), 'tie')}
        with _lock, path.open('a') as f:
            f.write(json.dumps(record) + '\n')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, [i for i in items if (i['arm'], i['prompt_uid']) not in done]))
    candidate = {(j['arm'], j['prompt_uid']): j for j in tq.rows(path)}
    reference = {(i['arm'], i['prompt_uid']): i for i in items}
    keys = sorted(set(candidate) & set(reference))
    agree = sum(not_worse(candidate[k]['correct'], candidate[k]['preference']) ==
                not_worse(reference[k]['correct'], reference[k]['preference']) for k in keys)
    rates = {}
    for k in keys:
        arm, rule = reference[k]['arm'], reference[k]['rule_id']
        rates.setdefault((arm, rule), [[], []])
        rates[(arm, rule)][0].append(not_worse(reference[k]['correct'], reference[k]['preference']))
        rates[(arm, rule)][1].append(not_worse(candidate[k]['correct'], candidate[k]['preference']))
    summary = {'model': model, 'pairs': len(keys), 'pair_agreement': agree / len(keys),
               'per_arm_rule_non_inferiority': {f'{a}|{r}': {'gpt-5.5': sum(v[0]) / len(v[0]), model: sum(v[1]) / len(v[1]), 'n': len(v[0])}
                                                for (a, r), v in sorted(rates.items())}}
    (OUT / f'agreement_{model}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'pairs': len(keys), 'pair_agreement': round(agree / len(keys), 3)}))
    for k, v in summary['per_arm_rule_non_inferiority'].items():
        print(f"{k:42s} gpt-5.5 {v['gpt-5.5']:.2f}  {model} {v[model]:.2f}  n={v['n']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['agreement'])
    parser.add_argument('--model', default='gpt-5.4-mini')
    parser.add_argument('--effort', default='medium')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    agreement(args.model, args.effort, args.workers)
