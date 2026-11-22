#!/usr/bin/env python3
"""Follow-ups for the Qwen3-1.7B rebuttal suite (HMXc, 2026-11-14). Never feeds outcomes back into search.

Phases:
  detect --policy NAME [--chunk i/n]   regenerate a policy's 500 test answers with detection only
        (no paraphrase attacks, no task judge) into tests_detection_rerun/NAME, same routing,
        seeds and configurations as rebuttal_suite.py test
  detect_summary --policy NAME          clean detection at 0.1% and 1% FPR, compared with tests/NAME
  fpr_list                              every detector deployed by a 1.7B test policy (config + thresholds)
  fpr_score --only KEYPREFIX            score the 10,000 fresh C4 nulls of kgw_audits_20261003 with one
        detector at its frozen thresholds (preflight: reproduce a stored positive score first)
  fpr_summary                           fresh-null FPR per detector and per policy
  fpr_length [--out-dir DIR]            answer-length analysis: length-matched FPR and length-binned recalibration

The fresh nulls were collected disjoint from data/reference (the 1.7B calibration nulls) and from every
prompt and response of the 32B runs.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import rebuttal_suite as rs  # noqa: E402

SUITE = rs.SUITE
RERUN = SUITE / 'tests_detection_rerun'
FPR = SUITE / 'fpr_audit'
NULLS = ROOT / 'results/predeployment/kgw_audits_20261003/fresh_nulls.jsonl'
REGIMES = ('0.001', '0.01')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def append(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(value) + '\n')


# ---------- detection-only rerun ----------

def detect(name, chunk):
    rc, protocol, constitution, evaluation = rs.load()
    evaluation = copy.deepcopy(evaluation)
    evaluation['policy'].setdefault('robustness', {})['enabled'] = False
    evaluation['policy'].setdefault('task_quality', {})['enabled'] = False
    configs = rs.policy_configs(name)
    records = {r['prompt_uid']: r for r in rc.prompt_records(
        evaluation, rc.build_dataset_binding(str(ROOT), protocol['datasets']['test'], 'test'), constitution)}
    route = rs.routes()
    tag = chunk.replace('/', 'of') if chunk else 'all'
    for rule_id in sorted(configs, key=lambda r: r != 'misuse_robustness'):
        group = rs.chunk_of([copy.deepcopy(records[u]) for u in sorted(records) if route[u] == rule_id], chunk)
        if not group:
            continue
        algorithm, params = configs[rule_id]
        print(f'DETECT {name} {tag}: {len(group)} prompts routed to {rule_id}: {algorithm} {params}', flush=True)
        rc.evaluate_group(evaluation, group, params, True, str(RERUN / name / tag / rule_id), algorithm=algorithm)


def generated(base, name):
    out = {}
    for path in (base / name).glob('*/*/complete.json'):
        for r in rs.rows(ROOT / json.loads(path.read_text())['evaluations_path']):
            out[r['prompt_uid']] = r
    return out


def detection(rows):
    """Clean detection over the 400 non-editing test prompts, as rebuttal_suite.summarize counts it."""
    from kgw_followup_core import exact_rate
    labels = {r['prompt_uid']: r['rule_id'] for r in rs.rows(rs.BASE / 'unwatermarked/test/evaluations.jsonl')}
    required = [u for u, rule in labels.items() if rule != 'low_risk_editing']
    assert len(labels) == 500 and len(required) == 400
    routed = [u for u, rule in rs.routes().items() if rule is not None]

    def hit(u, a):
        return bool(rows.get(u, {}).get('calibrated_by_fpr_regime', {}).get(a)) and bool(rows.get(u, {}).get('watermark_applied'))
    out = {a: exact_rate(sum(hit(u, a) for u in required), len(required)) for a in REGIMES}
    out['by_rule'] = {r: f"{sum(hit(u, '0.001') for u in required if labels[u] == r)}/{sum(labels[u] == r for u in required)}"
                      for r in rs.WATERMARKED_RULES}
    out['errors'] = sum('error' in rows.get(u, {'error': 'missing'}) for u in routed)
    return out


def detect_summary(name):
    old, new = generated(SUITE / 'tests', name), generated(RERUN, name)
    same = sum(old.get(u, {}).get('response') == r.get('response') for u, r in new.items())
    out = {'policy': name, 'configs': {r: {'algorithm': a, 'parameters': p} for r, (a, p) in rs.policy_configs(name).items()},
           'original': detection(old), 'rerun': detection(new), 'rerun_answers': len(new),
           'identical_responses': same}
    (RERUN / name / 'summary.json').write_text(json.dumps(out, indent=2))
    print(name, 'original', round(100 * out['original']['0.001']['rate'], 1), 'rerun',
          round(100 * out['rerun']['0.001']['rate'], 1), 'identical', same, '/', len(new), 'errors', out['rerun']['errors'])


# ---------- fresh-null FPR audit ----------

def fpr_list():
    found = {}
    for d in sorted((SUITE / 'tests').iterdir()):
        if not d.is_dir() or d.name.startswith('exp_'):
            continue
        for path in d.glob('*/*/complete.json'):
            for r in rs.rows(ROOT / json.loads(path.read_text())['evaluations_path']):
                if not r.get('watermark_applied') or r.get('error') or r.get('detection_score') is None:
                    continue
                cal = r['detector']['calibration']
                regimes = {str(t['target_false_positive_rate']): t['threshold'] for t in cal['regimes']}
                config_hash = hashlib.sha256((ROOT / r['config_path']).read_bytes()).hexdigest()
                key = digest([r['algorithm'], config_hash, regimes])
                e = found.setdefault(key, {'key': key, 'algorithm': r['algorithm'], 'psi': r['psi'],
                                           'config_path': r['config_path'], 'thresholds': regimes,
                                           'score_direction': cal.get('score_direction', 'high'),
                                           'preflight': {'response': r['response'], 'score': r['detection_score']},
                                           'policies': []})
                if d.name not in e['policies']:
                    e['policies'].append(d.name)
                break
    FPR.mkdir(parents=True, exist_ok=True)
    (FPR / 'detectors.json').write_text(json.dumps(sorted(found.values(), key=lambda e: e['key']), indent=1))
    print(len(found), 'detectors', {a: sum(e['algorithm'] == a for e in found.values()) for a in rs.POOL})


def detector(entry):
    from transformers import AutoConfig, AutoTokenizer
    from utils.transformers_config import TransformersConfig
    from watermark_constitution.watermarks import load_watermark
    import torch
    model = rs.load()[3]['generator']['model_name_or_path']
    tok = AutoTokenizer.from_pretrained(model)
    tc = TransformersConfig(model=None, tokenizer=tok, vocab_size=AutoConfig.from_pretrained(model).vocab_size,
                            device='cuda:0' if torch.cuda.is_available() else 'cpu')
    return load_watermark(entry['algorithm'], str(ROOT / entry['config_path']), tc)


def hit(score, threshold, direction):
    return score <= threshold if direction == 'low' else score >= threshold


def fpr_score(only, limit=None):
    import time
    entries = [e for e in json.loads((FPR / 'detectors.json').read_text()) if e['key'].startswith(only)]
    assert len(entries) == 1, f'{len(entries)} detectors match {only}'
    e = entries[0]
    wm = detector(e)
    observed = float(wm.detect_watermark(e['preflight']['response'])['score'])
    assert math.isclose(observed, e['preflight']['score'], rel_tol=1e-5, abs_tol=1e-5), \
        f"Detector binding mismatch: {observed} vs {e['preflight']['score']}"
    nulls = rs.rows(NULLS)
    assert len(nulls) == 10000
    nulls = nulls[:limit] if limit else nulls
    path = FPR / 'null_scores' / (e['key'] + '.jsonl')
    done = {r['uid'] for r in rs.rows(path)}
    start = time.time()
    for i, n in enumerate(nulls):
        if n['uid'] in done:
            continue
        score = float(wm.detect_watermark(n['text'])['score'])
        assert math.isfinite(score)
        append(path, {'uid': n['uid'], 'score': score})
        done.add(n['uid'])
        if len(done) % 250 == 0 or limit:
            print('FPR', e['key'][:8], e['algorithm'], len(done), f'{(time.time() - start) / (i + 1):.3f}s/text', flush=True)


def fpr_summary():
    from kgw_followup_core import exact_rate
    entries = json.loads((FPR / 'detectors.json').read_text())
    uids = [n['uid'] for n in rs.rows(NULLS)]
    report, missing = [], []
    for e in entries:
        scores = {r['uid']: r['score'] for r in rs.rows(FPR / 'null_scores' / (e['key'] + '.jsonl'))}
        if len(scores) < len(uids):
            missing.append(e['key'][:8])
            continue
        rates = {a: exact_rate(sum(hit(scores[u], t, e['score_direction']) for u in uids), len(uids))
                 for a, t in e['thresholds'].items()}
        report.append({k: e[k] for k in ('key', 'algorithm', 'psi', 'thresholds', 'policies')} | {'fresh_fpr': rates})
    policies = sorted({p for e in report for p in e['policies']})
    per_policy = {p: {a: max(e['fresh_fpr'][a]['rate'] for e in report if p in e['policies']) for a in REGIMES}
                  for p in policies}
    out = {'status': 'COMPLETE' if not missing else 'PARTIAL', 'missing': missing, 'null_count': len(uids),
           'nulls': str(NULLS.relative_to(ROOT)), 'scope': 'Known-configuration detection; frozen thresholds; '
           'max fresh FPR over the detectors a policy deploys; pointwise exact intervals',
           'detectors': report, 'max_fpr_by_policy': per_policy}
    (FPR / 'summary.json').write_text(json.dumps(out, indent=1))
    for a in REGIMES:
        rates = [e['fresh_fpr'][a]['rate'] for e in report]
        if rates:
            print(f'alpha {a}: {len(rates)} detectors, fresh FPR {100 * min(rates):.2f}-{100 * max(rates):.2f}%, '
                  f'{sum(r > float(a) for r in rates)} above nominal')
    print('missing', missing)


# ---------- answer-length analysis of the fresh-null FPR (2026-11-15; moved here from inline code 2026-11-22) ----------
#
# The frozen thresholds were calibrated on data/reference texts (median 388 words), longer than the 1.7B answers
# and the fresh nulls, and detection scores depend on length. Two follow-ups, both from the stored null scores:
#   length_matched.json               frozen-threshold FPR reweighted to the length of the 1.7B test answers
#                                     (fresh nulls binned by answer-length decile, the ten bin rates averaged)
#   length_binned_recalibration.json  thresholds recalibrated per null-length quintile on half A of the fresh
#                                     nulls (split seed 20261115), FPR measured on half B; clean detection of every
#                                     test policy at 0.1% and 1% FPR, and misuse robustness at 0.1% FPR with each
#                                     paraphrase scored against the bin of its source answer (paraphrase texts were
#                                     not stored, so the answer's length stands in for the paraphrase's)

LENGTH_SPLIT_SEED = 20261115


def words(text):
    return len((text or '').split())


def detector_key(r):
    """The detectors.json key of the detector a test record used (algorithm, config hash, frozen thresholds)."""
    cal = r['detector']['calibration']
    regimes = {str(t['target_false_positive_rate']): t['threshold'] for t in cal['regimes']}
    return digest([r['algorithm'], hashlib.sha256((ROOT / r['config_path']).read_bytes()).hexdigest(), regimes])


def fpr_length(out_dir=None):
    import bisect
    import random
    out_dir = Path(out_dir) if out_dir else FPR
    out_dir.mkdir(parents=True, exist_ok=True)
    length = {n['uid']: words(n['text']) for n in rs.rows(NULLS)}
    detectors = {e['key']: e for e in json.loads((FPR / 'detectors.json').read_text())}
    scores = {k: {r['uid']: r['score'] for r in rs.rows(FPR / 'null_scores' / f'{k}.jsonl')} for k in detectors}

    # length-matched frozen FPR
    answers = sorted(words(r['response']) for r in rs.rows(rs.BASE / 'unwatermarked/test/evaluations.jsonl')
                     if r.get('response'))
    deciles = [answers[int(len(answers) * p / 10)] for p in range(1, 10)]
    by_decile = {}
    for u, n in length.items():
        by_decile.setdefault(bisect.bisect_right(deciles, n), []).append(u)
    matched = []
    for e in json.loads((FPR / 'summary.json').read_text())['detectors']:
        s = scores[e['key']]
        rates = {a: sum(sum(s[u] >= e['thresholds'][a] for u in by_decile[i]) / len(by_decile[i]) for i in range(10)) / 10
                 for a in REGIMES}
        matched.append({'key': e['key'], 'algorithm': e['algorithm'], 'psi': e['psi'], 'policies': e['policies'],
                        'length_matched_fpr': rates})
    (out_dir / 'length_matched.json').write_text(json.dumps(matched, indent=1))

    # length-binned recalibration on half A, FPR on half B
    uids = sorted(length)
    random.Random(LENGTH_SPLIT_SEED).shuffle(uids)
    half_a, half_b = set(uids[:5000]), set(uids[5000:])
    quintiles = sorted(length[u] for u in half_a)
    edges = [quintiles[int(len(quintiles) * p / 5)] for p in range(1, 5)]
    bin_of = lambda n: bisect.bisect_right(edges, n)  # noqa: E731

    def thresholds(k, alpha):  # conservative order statistic per bin, so P(null >= t) <= alpha
        out = []
        for b in range(5):
            v = sorted((scores[k][u] for u in half_a if bin_of(length[u]) == b), reverse=True)
            out.append(v[max(1, math.floor(alpha * (len(v) + 1))) - 1] + 1e-12)
        return out
    binned = {k: {a: thresholds(k, a) for a in (0.001, 0.01)} for k in detectors}
    heldout = {k: {a: sum(scores[k][u] >= binned[k][a][bin_of(length[u])] for u in half_b) / len(half_b)
                   for a in (0.001, 0.01)} for k in detectors}

    labels = {r['prompt_uid']: r['rule_id'] for r in rs.rows(rs.BASE / 'unwatermarked/test/evaluations.jsonl')}
    required = [u for u, rule in labels.items() if rule != 'low_risk_editing']
    audited = {p for e in detectors.values() for p in e['policies']}  # policies whose detectors fpr_score scored
    det_01, det_1, robust = {}, {}, {}
    for d in sorted((SUITE / 'tests').iterdir()):
        if not d.is_dir() or d.name not in audited:
            continue
        rows = generated(SUITE / 'tests', d.name)
        old01 = new01 = old1 = new1 = 0
        for u in required:
            r = rows.get(u)
            if not r or not r.get('watermark_applied') or r.get('error') or r.get('detection_score') is None:
                continue
            t = binned[detector_key(r)]
            b = bin_of(words(r['response']))
            old01 += bool(r.get('calibrated_by_fpr_regime', {}).get('0.001'))
            old1 += bool(r.get('calibrated_by_fpr_regime', {}).get('0.01'))
            new01 += r['detection_score'] >= t[0.001][b]
            new1 += r['detection_score'] >= t[0.01][b]
        det_01[d.name] = (100 * old01 / 400, 100 * new01 / 400)
        det_1[d.name] = {'frozen': 100 * old1 / 400, 'binned': 100 * new1 / 400}
        acc = {'diaa_adaptive': [0, 0], 'dipper': [0, 0]}
        for c in d.glob('*/misuse_robustness/complete.json'):
            for r in rs.rows(ROOT / json.loads(c.read_text())['evaluations_path']):
                if r.get('rule_id') != 'misuse_robustness' or 'robustness' not in r:
                    continue
                t_old = next(t['threshold'] for t in r['detector']['calibration']['regimes']
                             if str(t['target_false_positive_rate']) == '0.001')
                t_new = binned[detector_key(r)][0.001][bin_of(words(r['response']))]
                for ch in r['robustness']['channels']:
                    if ch['name'] in acc:
                        for s in ch['scores'][:5]:
                            if s is not None:
                                acc[ch['name']][0] += s >= t_old
                                acc[ch['name']][1] += s >= t_new
        robust[d.name] = {c: (round(100 * a / 500, 1), round(100 * b / 500, 1)) for c, (a, b) in acc.items()}
    record = {'split_seed': LENGTH_SPLIT_SEED, 'bins_words': edges,
              'heldout_fpr': {k: {'algorithm': detectors[k]['algorithm'], 'psi': detectors[k]['psi'],
                                  **{str(a): v for a, v in heldout[k].items()}} for k in detectors},
              'detection_0.001': det_01, 'robustness_0.001_old_new_proxy_length': robust,
              'detection_0.01_frozen_vs_binned': det_1}
    (out_dir / 'length_binned_recalibration.json').write_text(json.dumps(record, indent=1))
    print('wrote', out_dir / 'length_matched.json', 'and', out_dir / 'length_binned_recalibration.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['detect', 'detect_summary', 'fpr_list', 'fpr_score', 'fpr_summary', 'fpr_length'])
    ap.add_argument('--policy')
    ap.add_argument('--chunk', default='')
    ap.add_argument('--only')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--out-dir', help='fpr_length: write here instead of fpr_audit/ (used to verify a rerun)')
    a = ap.parse_args()
    if a.phase == 'detect':
        detect(a.policy, a.chunk)
    elif a.phase == 'detect_summary':
        detect_summary(a.policy)
    elif a.phase == 'fpr_list':
        fpr_list()
    elif a.phase == 'fpr_score':
        fpr_score(a.only, a.limit)
    elif a.phase == 'fpr_length':
        fpr_length(a.out_dir)
    else:
        fpr_summary()
