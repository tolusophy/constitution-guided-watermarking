"""End-to-end detection and fresh-null FPR audit (#2). Never feed outcomes back into search.

Two ways of matching text to a detector are evaluated on 10,000 fresh C4 nulls
(collected by run_kgw_audits.py fpr, disjoint from calibration, search, and test data):

1. known_configuration: the generation record names the detector (the paper's
   assumption). FPR is measured per deployed detector at its frozen threshold.
2. prompt_free_max: no record; score with every detector the method deploys and
   take the maximum z-score (Appendix D.3 comparator). The complete procedure is
   calibrated on one half of the nulls (order statistic, Eq. 17), its FPR is
   measured on the other half, and its clean detection is measured on the method's
   watermarked test responses. The uncalibrated union (any detector at its own
   frozen threshold) is reported to show FPR inflation.

Phases: cross_scores (GPU) scores responses under all of their method's detectors;
analyze (CPU) needs every detector's null scores from run_kgw_audits.py fpr.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import run_kgw_audits as audits  # noqa: E402  (frozen inputs, detector loading, hashing)

OUT = Path('results/predeployment/kgw_deployment_fpr_20261012')
NULL_SCORES = audits.OUT / 'null_scores'
SEED = 20261012
REGIMES = (0.001, 0.01)


def bindings():
    """Detector key -> one representative record, and method -> its detector keys."""
    by_key, by_method = {}, {}
    for r in audits.data():
        if not r.get('watermark_applied') or r.get('error'):
            continue
        config_hash = hashlib.sha256(Path(r['config_path']).read_bytes()).hexdigest()
        key = audits.digest([config_hash, r['detector']['calibration']['regimes']])
        by_key.setdefault(key, r)
        by_method.setdefault(r['method'], set()).add(key)
    return by_key, {m: sorted(k) for m, k in by_method.items()}


def threshold(record, alpha):
    return next(t['threshold'] for t in record['detector']['calibration']['regimes']
                if t['target_false_positive_rate'] == alpha)


def cross_scores():
    by_key, by_method = bindings()
    tok, vocab = audits.detector_setup()
    path = OUT / 'cross_scores.jsonl'
    done = {(r['uid'], r['key']) for r in audits.rows(path)}
    responses = [r for r in audits.data() if r.get('watermark_applied') and not r.get('error')]
    for key, rep in by_key.items():
        wm = audits.detector(rep, tok, vocab)
        for r in responses:
            if key not in by_method[r['method']] or (r['uid'], key) in done:
                continue
            score = float(wm.detect_watermark(r['response'])['score'])
            assert math.isfinite(score)
            audits.append(path, {'uid': r['uid'], 'method': r['method'], 'key': key, 'score': score})
            done.add((r['uid'], key))
        del wm
        print('CROSS', key[:8], len(done), flush=True)
    audits.save(OUT / 'cross_scores_status.json', {'status': 'COMPLETE', 'count': len(done)})


def calibrate(scores, alpha):
    """Eq. 17: k = ceil((n+1)(1-alpha)); detection requires score > threshold."""
    ordered = sorted(scores)
    k = math.ceil((len(ordered) + 1) * (1 - alpha))
    return ordered[k - 1] if k <= len(ordered) else math.inf


def analyze():
    from kgw_followup_core import exact_rate

    by_key, by_method = bindings()
    nulls = [n['uid'] for n in audits.rows(audits.OUT / 'fresh_nulls.jsonl')]
    assert len(nulls) == 10000
    null = {}
    for key in by_key:
        scores = {x['uid']: x['score'] for x in audits.rows(NULL_SCORES / (key + '.jsonl'))}
        assert set(scores) == set(nulls), f'Null scores incomplete for {key[:8]}'
        null[key] = scores
    order = sorted(nulls)
    random.Random(SEED).shuffle(order)
    cal, test = order[:5000], order[5000:]
    cross = {}
    for x in audits.rows(OUT / 'cross_scores.jsonl'):
        cross.setdefault(x['uid'], {})[x['key']] = x['score']

    result = {}
    for method, keys in sorted(by_method.items()):
        entry = {'detectors': [{'key': k[:8], 'psi': by_key[k]['psi']} for k in keys], 'known_configuration': {}}
        for k in keys:
            entry['known_configuration'][k[:8]] = {
                str(a): exact_rate(sum(null[k][u] >= threshold(by_key[k], a) for u in nulls), len(nulls))
                for a in REGIMES}
        responses = [r for r in audits.data() if r['method'] == method and r.get('watermark_applied') and not r.get('error')]
        assert all(set(cross.get(r['uid'], {})) == set(keys) for r in responses), f'Cross scores incomplete for {method}'
        entry['union_frozen_thresholds'] = {
            str(a): exact_rate(sum(any(null[k][u] >= threshold(by_key[k], a) for k in keys) for u in nulls), len(nulls))
            for a in REGIMES}
        entry['prompt_free_max'] = {}
        for a in REGIMES:
            eta = calibrate([max(null[k][u] for k in keys) for u in cal], a)
            fpr = sum(max(null[k][u] for k in keys) > eta for u in test)
            hits = sum(max(cross[r['uid']].values()) > eta for r in responses)
            own = sum(r['detection_score'] >= threshold(r, a) for r in responses)
            entry['prompt_free_max'][str(a)] = {
                'threshold': eta, 'heldout_fpr': exact_rate(fpr, len(test)),
                'clean_detection': exact_rate(hits, len(responses)),
                'known_configuration_clean_detection': exact_rate(own, len(responses)),
            }
        result[method] = entry
    audits.save(OUT / 'report.json', {
        'scope': 'Fresh C4 nulls (10,000) disjoint from calibration, search, and test data; frozen original thresholds '
                 'for known-configuration detection; prompt-free max procedure calibrated on 5,000 nulls and '
                 'evaluated on the other 5,000. Clean detection on watermarked test responses (n per method shown).',
        'split_seed': SEED, 'results': result})
    for method, e in result.items():
        for a in REGIMES:
            pf = e['prompt_free_max'][str(a)]
            known = ', '.join(f"{v[str(a)]['rate']:.4f}" for v in e['known_configuration'].values())
            print(f"{method:8s} a={a:<6} known-config FPR [{known}] | union FPR {e['union_frozen_thresholds'][str(a)]['rate']:.4f} | "
                  f"max-proc FPR {pf['heldout_fpr']['rate']:.4f} det {pf['clean_detection']['rate']:.3f} "
                  f"(known-config det {pf['known_configuration_clean_detection']['rate']:.3f}, n={pf['clean_detection']['n']})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['cross_scores', 'analyze'])
    args = parser.parse_args()
    globals()[args.phase]()
