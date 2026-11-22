"""Repetition-aware KGW detection audit (#2 follow-up). Never feeds back into search.

For each distinct deployed detector setting (gamma, prefix_length, f_scheme), scores with
ignore_repeated_ngrams=True:
  cal     the original 5,000 calibration nulls (data/reference/d0_qwen3_32b) -> new thresholds
  fresh   the 10,000 fresh C4 nulls from the #2 audit -> FPR at the new thresholds
  clean   every watermarked test answer that used this detector (Fixed A/B, paper C-KGW,
          random search, hand policy)
  attack  every saved paraphrase text attacked under this detector (Run A, hand policy,
          and the #1 fresh re-draws)
and compares against the default detector (saved scores and thresholds).
Phases: score --detector NAME (GPU, one shard); report (CPU).
"""
import argparse
import glob
import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

OUT = ROOT / 'results/predeployment/dedup_audit_20261019'
CAL = ROOT / 'data/reference/d0_qwen3_32b/natural/calibration.jsonl'
FRESH = ROOT / 'results/predeployment/kgw_audits_20261003/fresh_nulls.jsonl'
REGIMES = (0.01, 0.001)
ANSWERS = {
    'fixed_A': 'results/predeployment/kgw_compact_20260908/test/fixed_kgw_gamma025_delta4_ctx3/groups/*/evaluations.jsonl',
    'fixed_B': 'results/predeployment/kgw_compact_20260908/test/fixed_kgw_gamma05_delta2_ctx1/groups/*/evaluations.jsonl',
    'ckgw_paper': 'results/predeployment/kgw_paper_policy_20261015/test/constitutional/groups/*/evaluations.jsonl',
    'random': 'results/predeployment/kgw_followups_20260914/optimizers/random/test/*/evaluations.jsonl',
    'hand': 'results/predeployment/fair_baselines_20261017/hand/*/evaluations.jsonl',
}
# Saved paraphrase texts: (method, file); each row has prompt_uid, channel, text, score, thresholds.
ATTACKS = {
    'ckgw_paper': 'results/predeployment/kgw_paper_policy_20261015/robustness/attacks.jsonl',
    'hand': 'results/predeployment/fair_baselines_20261017/hand/attacks.jsonl',
    'redraw': 'results/predeployment/kgw_paraphrase_validity_20261011/attacks.jsonl',
}


def rows(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def detector_key(psi):
    return f"g{round(float(psi['gamma']), 4)}_h{int(psi['prefix_length'])}_{psi['f_scheme']}"


def canonical(key):
    # With prefix_length 1, time and additive seeding are identical (prf[token % V]).
    return key.replace('_h1_additive', '_h1_time')


def answers():
    out = []
    for method, pattern in ANSWERS.items():
        for f in sorted(glob.glob(str(ROOT / pattern))):
            for r in rows(f):
                if r.get('watermark_applied') and not r.get('error') and r.get('psi'):
                    out.append({'method': method, 'prompt_uid': r['prompt_uid'], 'rule_id': r['rule_id'],
                                'detector': canonical(detector_key(r['psi'])), 'config_path': r['config_path'],
                                'text': r['response'], 'default_score': r['detection_score'],
                                'default_thresholds': {str(t['target_false_positive_rate']): t['threshold']
                                                       for t in r['detector']['calibration']['regimes']}})
    return out


def attack_texts(by_source_detector):
    out = []
    for source, path in ATTACKS.items():
        for a in rows(ROOT / path):
            method = a.get('method', source)
            uid = a.get('source_uid', f"{method}:{a['prompt_uid']}") if source == 'redraw' else f"{method}:{a['prompt_uid']}"
            detector = by_source_detector.get((method, a['prompt_uid'])) if source != 'redraw' else by_source_detector.get(('redraw', uid))
            if detector is None or not (a.get('text') or '').strip():
                continue
            out.append({'source': source, 'method': method, 'prompt_uid': a['prompt_uid'], 'channel': a['channel'],
                        'detector': detector, 'text': a['text'], 'default_score': a['score'],
                        'default_thresholds': a['thresholds'], 'uid': a['uid']})
    return out


def plan():
    ans = answers()
    lookup = {(a['method'], a['prompt_uid']): a['detector'] for a in ans}
    # #1 re-draws: methods agent/random/fixed_A/fixed_B from the Oct-3 audit response set.
    audit = json.loads((ROOT / 'results/predeployment/kgw_audits_20261003/responses.json').read_text())
    for r in audit:
        if r.get('watermark_applied') and r.get('psi'):
            lookup[('redraw', r['uid'])] = canonical(detector_key(r['psi']))
    configs = {}
    for a in ans:
        configs.setdefault(a['detector'], a['config_path'])
    for r in audit:
        if r.get('watermark_applied') and r.get('psi'):
            configs.setdefault(canonical(detector_key(r['psi'])), r['config_path'])
    return ans, attack_texts(lookup), configs


def score(name):
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from utils.transformers_config import TransformersConfig
    from watermark_constitution.watermarks import load_watermark

    ans, atk, configs = plan()
    config = json.loads((ROOT / configs[name]).read_text())
    config['ignore_repeated_ngrams'] = True
    path = Path(tempfile.mkdtemp()) / 'kgw.json'
    path.write_text(json.dumps(config))
    from huggingface_hub import constants  # noqa: F401  (offline cache resolved via env)
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-32B')
    vocab = AutoConfig.from_pretrained('Qwen/Qwen3-32B').vocab_size
    wm = load_watermark('KGW', str(path), TransformersConfig(model=None, tokenizer=tokenizer, vocab_size=vocab, device='cuda:0'))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    jobs = {'cal': [(f"cal:{i}", r['text']) for i, r in enumerate(rows(CAL))],
            'fresh': [(r['uid'], r['text']) for r in rows(FRESH)],
            'clean': [(f"{a['method']}:{a['prompt_uid']}", a['text']) for a in ans if a['detector'] == name],
            'attack': [(a['uid'] + '@' + a['source'], a['text']) for a in atk if a['detector'] == name]}
    for kind, items in jobs.items():
        target = out / f'{kind}.jsonl'
        done = {r['id'] for r in rows(target)}
        with target.open('a') as f:
            for i, (uid, text) in enumerate(items):
                if uid in done:
                    continue
                try:
                    value = float(wm.detect_watermark(text)['score'])
                except ValueError:  # Too short to score after deduplication.
                    value = float('-inf')
                f.write(json.dumps({'id': uid, 'score': value}) + '\n')
                if i % 500 == 0:
                    f.flush()
                    print(name, kind, i, '/', len(items), flush=True)
    (out / 'status.json').write_text(json.dumps({'status': 'COMPLETE', **{k: len(v) for k, v in jobs.items()}}))


def report():
    from kgw_followup_core import calibrate_threshold, cluster_rate, exact_rate

    ans, atk, configs = plan()
    result = {'detectors': {}, 'methods': {}}
    thresholds = {}
    for name in sorted(configs):
        d = OUT / name
        assert json.loads((d / 'status.json').read_text())['status'] == 'COMPLETE', name
        cal = [r['score'] for r in rows(d / 'cal.jsonl')]
        fresh = [r['score'] for r in rows(d / 'fresh.jsonl')]
        thresholds[name] = {str(a): calibrate_threshold(cal, a) for a in REGIMES}
        result['detectors'][name] = {
            'thresholds': thresholds[name],
            'fresh_fpr': {str(a): exact_rate(sum(s > thresholds[name][str(a)] for s in fresh), len(fresh)) for a in REGIMES}}
    scores = {name: {r['id']: r['score'] for kind in ('clean', 'attack') for r in rows(OUT / name / f'{kind}.jsonl')}
              for name in configs}
    by_method = defaultdict(list)
    for a in ans:
        by_method[a['method']].append(a)
    for method, items in by_method.items():
        required = [a for a in items if a['rule_id'] != 'low_risk_editing']
        entry = {'n_watermarked': len(required), 'detectors': sorted({a['detector'] for a in required})}
        for alpha in map(str, REGIMES):
            entry[f'clean_default@{alpha}'] = sum(a['default_score'] >= a['default_thresholds'][alpha] for a in required) / len(required)
            entry[f'clean_dedup@{alpha}'] = sum(scores[a['detector']][f"{a['method']}:{a['prompt_uid']}"] > thresholds[a['detector']][alpha]
                                                for a in required) / len(required)
        result['methods'][method] = entry
    robustness = {}
    for source in ATTACKS:
        group = defaultdict(list)
        for a in atk:
            if a['source'] == source:
                group[(a['method'], a['channel'])].append(a)
        for (method, channel), items in group.items():
            r = {'attempts_scored': len(items)}
            for alpha in map(str, REGIMES):
                r[f'default@{alpha}'] = cluster_rate([(a['prompt_uid'], a['default_score'] is not None and a['default_score'] >= a['default_thresholds'][alpha]) for a in items])['rate']
                r[f'dedup@{alpha}'] = cluster_rate([(a['prompt_uid'], scores[a['detector']][a['uid'] + '@' + source] > thresholds[a['detector']][alpha]) for a in items])['rate']
            robustness[f'{source}:{method}:{channel}'] = r
    result['robustness'] = robustness
    (OUT / 'report.json').write_text(json.dumps(result, indent=2))
    for name, d in result['detectors'].items():
        print(f"{name:22s} fresh FPR dedup @1% {d['fresh_fpr']['0.01']['rate']*100:.2f}% @0.1% {d['fresh_fpr']['0.001']['rate']*100:.2f}%")
    for method, e in result['methods'].items():
        print(f"{method:11s} clean @0.1% default {e['clean_default@0.001']*100:.1f} -> dedup {e['clean_dedup@0.001']*100:.1f} | @1% {e['clean_default@0.01']*100:.1f} -> {e['clean_dedup@0.01']*100:.1f}")
    for k, r in robustness.items():
        print(f"{k:38s} n={r['attempts_scored']:4d} @0.1% default {r['default@0.001']*100:.1f} -> dedup {r['dedup@0.001']*100:.1f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['plan', 'score', 'report'])
    parser.add_argument('--detector')
    args = parser.parse_args()
    if args.phase == 'plan':
        ans, atk, configs = plan()
        from collections import Counter
        print('detectors:', {k: v for k, v in configs.items()})
        print('clean per detector:', Counter(a['detector'] for a in ans))
        print('attacks per detector:', Counter((a['detector'], a['source']) for a in atk))
    elif args.phase == 'score':
        score(args.detector)
    else:
        report()
