#!/usr/bin/env python3
"""Watermark hyperparameter sweeps on Qwen3-1.7B: how each algorithm's hyperparameters move detection,
robustness and quality. No constitution, no routing, no search. One output folder per algorithm.

KGW (2026-11-17, 37 configurations): delta {1,2,4,8,16} x gamma {0.2,0.25,0.5,0.6,0.75} at h=1, time,
    plus context length h {2,3,4} x scheme {time, additive, min, skip} at delta=4, gamma=0.25
    (with h=1 every scheme is the same function of one token, so h=1 appears only in the grid).
Unigram (2026-11-18, 25): the same delta x gamma grid (Unigram has no context window).
SynthID (2026-11-18, 23): n-gram length {2,3,5,7,10} x {non-distortionary, distortionary with 2, 3 or 4
    leaves} at depth 30 (all keys of config/SynthID.json), plus depth (number of tournament keys)
    {5,10,20} at the default n-gram 5, non-distortionary. num_leaves only acts in distortionary mode.

Per configuration, on the 100 general-generation test prompts of the 1.7B suite (rebuttal_1b_20261109):
  - watermarked answer (same generator, decoding and per-prompt seeds as the suite);
  - perplexity of the answer (the suite's quality model, Qwen2.5-7B-Instruct);
  - one DIAA paraphrase per answer (KGW-removal adapter on Llama-3.1-8B), text stored;
  - detection of answers and paraphrases at thresholds calibrated per length bin on half of the
    10,000 fresh C4 nulls (kgw_audits_20261003), 0.1% and 1% FPR; the other half measures FPR.

Phases (all take --algorithm, default KGW):
  configs                    list the configurations
  run --part i/n             generate, score PPL and attack the configurations of part i
  nulls --part i/n           score the fresh nulls with each distinct detector
  summarize                  metrics per configuration -> results.csv, results.json
  plot                       figures/
"""
import argparse
import bisect
import copy
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import rebuttal_suite as rs  # noqa: E402  (REBUTTAL_SUITE=rebuttal_1b_20261109)

OUTS = {'KGW': 'kgw_sweep_1b_20261117', 'Unigram': 'unigram_sweep_1b_20261118', 'SynthID': 'synthid_sweep_1b_20261118'}
NULLS = ROOT / 'results/predeployment/kgw_audits_20261003/fresh_nulls.jsonl'
SPLIT_SEED = 20261115  # same calibration/held-out split as the 1.7B FPR audit
N_BINS = 5
ALPHAS = (0.001, 0.01)
DELTAS = (1, 2, 4, 8, 16)
GAMMAS = (0.2, 0.25, 0.5, 0.6, 0.75)
NGRAMS = (2, 3, 5, 7, 10)
SYNTHID_MODES = (('non-distortionary', 2), ('distortionary', 2), ('distortionary', 3), ('distortionary', 4))
SYNTHID_DEPTHS = (5, 10, 20)
REPEAT_LIMIT = 0.3  # an answer is repetitive when over 30% of its word trigrams are repeats

ALGO = 'KGW'
OUT = ROOT / 'results/predeployment' / OUTS[ALGO]


def synthid_keys():
    return json.loads((ROOT / 'config/SynthID.json').read_text())['keys']


def configs():
    if ALGO == 'KGW':
        out = [{'gamma': g, 'delta': d, 'prefix_length': 1, 'f_scheme': 'time'} for g in GAMMAS for d in DELTAS]
        out += [{'gamma': 0.25, 'delta': 4, 'prefix_length': h, 'f_scheme': s}
                for h in (2, 3, 4) for s in ('time', 'additive', 'min', 'skip')]
        return out
    if ALGO == 'Unigram':
        return [{'gamma': g, 'delta': float(d)} for g in GAMMAS for d in DELTAS]
    out = [{'ngram_len': n, 'num_leaves': leaves, 'watermark_mode': mode} for n in NGRAMS for mode, leaves in SYNTHID_MODES]
    out += [{'ngram_len': 5, 'num_leaves': 2, 'watermark_mode': 'non-distortionary', 'keys': synthid_keys()[:k]}
            for k in SYNTHID_DEPTHS]
    return out


def depth(p):
    return len(p.get('keys', synthid_keys()))


def cid(p):
    if ALGO == 'KGW':
        return f"g{p['gamma']}_d{p['delta']}_h{p['prefix_length']}_{p['f_scheme']}"
    if ALGO == 'Unigram':
        return f"g{p['gamma']}_d{p['delta']:g}"
    mode = 'nd' if p['watermark_mode'] == 'non-distortionary' else f"d{p['num_leaves']}"
    return f"n{p['ngram_len']}_{mode}_k{depth(p)}"


def detector_id(p):
    if ALGO == 'KGW':  # null scores do not depend on delta
        return f"g{p['gamma']}_h{p['prefix_length']}_{p['f_scheme']}"
    if ALGO == 'Unigram':
        return f"g{p['gamma']}"
    return cid(p)


def row_parameters(p):
    """Plain columns for results.csv (SynthID keys become their count)."""
    if ALGO != 'SynthID':
        return dict(p)
    return {'ngram_len': p['ngram_len'], 'watermark_mode': p['watermark_mode'], 'num_leaves': p['num_leaves'],
            'depth': depth(p)}


def part_of(items, part):
    i, n = map(int, part.split('/'))
    return [x for k, x in enumerate(items) if k % n == i]


def evaluation_config():
    rc, protocol, constitution, evaluation = rs.load()
    ev = copy.deepcopy(evaluation)
    diaa = next(c for c in ev['policy']['robustness']['attack_channels'] if c['name'] == 'diaa_adaptive')
    ev['policy']['robustness']['attack_channels'] = [dict(diaa, num_paraphrases=1)]
    ev['policy'].setdefault('task_quality', {})['enabled'] = False
    ev['policy']['calibration']['cache_dir'] = str((OUT / 'detector_cache').relative_to(ROOT))
    return rc, protocol, constitution, ev


def prompts(rc, protocol, constitution, ev):
    records = rc.prompt_records(ev, rc.build_dataset_binding(str(ROOT), protocol['datasets']['test'], 'test'), constitution)
    out = []
    for r in sorted(records, key=lambda r: r['prompt_uid']):
        if r['rule_id'] == 'general_generation':
            r = copy.deepcopy(r)
            r.pop('active_gates', None)  # no constitution: every answer is attacked
            out.append(r)
    assert len(out) == 100, len(out)
    return out


def keep_paraphrase_texts():
    """Store each paraphrase with its score, so robustness can use length-binned thresholds."""
    from watermark_constitution.policy import evaluator as E
    original = E.post_attack_detection

    def post_attack_detection(watermark, response, prompt, attack_channels, detector_calibration=None):
        texts = []

        class Recording:
            def __init__(self, editor):
                self.editor = editor

            def edit(self, text, reference=None):
                try:
                    out = self.editor.edit(text, reference=reference)
                except Exception:
                    texts.append('')
                    raise
                texts.append(out)
                return out
        wrapped = [dict(c, editor=Recording(c['editor'])) for c in attack_channels]
        result = original(watermark, response, prompt, wrapped, detector_calibration)
        k = 0
        for c in result['channels']:
            n = len(c['scores'])
            c['texts'] = texts[k:k + n] + [''] * max(0, n - len(texts[k:k + n]))
            k += n
        return result
    E.post_attack_detection = post_attack_detection


def run(part):
    rc, protocol, constitution, ev = evaluation_config()
    group = prompts(rc, protocol, constitution, ev)
    keep_paraphrase_texts()
    for p in part_of(configs(), part):
        print('SWEEP', ALGO, cid(p), flush=True)
        rc.evaluate_group(ev, copy.deepcopy(group), p, True, str(OUT / 'runs' / cid(p)), algorithm=ALGO)


def nulls(part):
    from transformers import AutoConfig, AutoTokenizer
    from utils.transformers_config import TransformersConfig
    from watermark_constitution.policy.evaluator import build_variants_for_algorithm, normalize_policy_config
    from watermark_constitution.watermarks import load_watermark
    _, _, _, ev = evaluation_config()
    model = ev['generator']['model_name_or_path']
    tok = AutoTokenizer.from_pretrained(model)
    # KGW and SynthID derive their keys with torch generators on the detector's device: score on the GPU.
    tc = TransformersConfig(model=None, tokenizer=tok, vocab_size=AutoConfig.from_pretrained(model).vocab_size, device='cuda:0')
    texts = rs.rows(NULLS)
    assert len(texts) == 10000
    seen = {}
    for p in configs():
        seen.setdefault(detector_id(p), p)
    for did, p in part_of(sorted(seen.items()), part):
        cfg = copy.deepcopy(ev)
        cfg['run']['output_dir'] = str(OUT / 'null_detectors' / did)
        cfg['policy'].update(candidates=[{'algorithm': ALGO, 'parameters': p}], certification_only=False, apply_watermark=True)
        cfg = normalize_policy_config(cfg)
        variant = build_variants_for_algorithm(cfg, ALGO)[0]
        wm = load_watermark(ALGO, variant['config_path'], tc)
        path = OUT / 'null_scores' / f'{did}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {r['uid'] for r in rs.rows(path)}
        with path.open('a') as handle:
            for n in texts:
                if n['uid'] in done:
                    continue
                handle.write(json.dumps({'uid': n['uid'], 'score': float(wm.detect_watermark(n['text'])['score'])}) + '\n')
                done.add(n['uid'])
                if len(done) % 500 == 0:
                    handle.flush()  # keep progress if the job hits its time limit
        (OUT / 'null_scores' / f'{did}.config.json').write_text(json.dumps({'parameters': p, 'config_path': variant['config_path'],
                                                                            'config_sha256': hashlib.sha256(Path(variant['config_path']).read_bytes()).hexdigest()}))
        print('NULLS', ALGO, did, flush=True)


# ---------- analysis ----------

def words(text):
    return len((text or '').split())


def repeated_trigrams(text):
    w = text.split()
    grams = list(zip(w, w[1:], w[2:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def thresholds():
    """Per detector and alpha: per-length-bin thresholds from calibration half A; held-out FPR on half B."""
    texts = rs.rows(NULLS)
    length = {n['uid']: words(n['text']) for n in texts}
    uids = sorted(length)
    random.Random(SPLIT_SEED).shuffle(uids)
    a_half, b_half = uids[:5000], uids[5000:]
    la = sorted(length[u] for u in a_half)
    edges = [la[int(len(la) * k / N_BINS)] for k in range(1, N_BINS)]
    out = {}
    for path in sorted((OUT / 'null_scores').glob('*.jsonl')):
        s = {r['uid']: r['score'] for r in rs.rows(path)}
        if len(s) < 10000:  # still being scored
            continue
        t = {}
        for a in ALPHAS:
            bins = []
            for b in range(N_BINS):
                v = sorted((s[u] for u in a_half if bisect.bisect_right(edges, length[u]) == b), reverse=True)
                bins.append(v[max(1, math.floor(a * (len(v) + 1))) - 1] + 1e-12)
            heldout = sum(s[u] >= bins[bisect.bisect_right(edges, length[u])] for u in b_half) / len(b_half)
            t[str(a)] = {'bins': bins, 'heldout_fpr': heldout}
        out[path.stem] = t
    return edges, out


def config_metrics(p, thr, edges, unmarked, uids=None):
    """Metrics of one configuration over its answers (all 100 prompts, or the prompt_uids in uids)."""
    from kgw_followup_core import cluster_rate, exact_rate
    done = OUT / 'runs' / cid(p) / 'complete.json'
    latest = {}
    for r in rs.rows(ROOT / json.loads(done.read_text())['evaluations_path']):
        latest[r['prompt_uid']] = r  # single-card mode appends each record again after its attack
    recs = list(latest.values())
    assert len(recs) == 100 and not any(r.get('_robustness_pending') for r in recs), (cid(p), len(recs))
    assert all(r.get('detector', {}).get('calibration', {}).get('score_direction', 'high') == 'high' for r in recs)
    null_cfg = json.loads((OUT / 'null_scores' / f'{detector_id(p)}.config.json').read_text())
    own = hashlib.sha256((ROOT / recs[0]['config_path']).read_bytes()).hexdigest()
    if null_cfg['parameters'] == p:
        assert own == null_cfg['config_sha256'], f'null detector differs from {cid(p)}'
    if uids is not None:
        recs = [r for r in recs if r['prompt_uid'] in uids]
        assert len(recs) == len(uids), (cid(p), len(recs), len(uids))
    n = len(recs)
    t = thr[detector_id(p)]
    bin_of = lambda text: bisect.bisect_right(edges, words(text))  # noqa: E731
    row = {'config': cid(p), **row_parameters(p), 'prompts': n, 'errors': sum('error' in r for r in recs)}
    ok = [r for r in recs if 'error' not in r and r.get('detection_score') is not None]
    for a in ALPHAS:
        k = str(a)
        row[f'detection@{k}'] = exact_rate(sum(r['detection_score'] >= t[k]['bins'][bin_of(r['response'])] for r in ok), n)['rate']
        obs = []
        for r in ok:
            c = r['robustness']['channels'][0]
            for score, text in zip(c['scores'], c['texts']):
                obs.append((r['prompt_uid'], score is not None and bool(text.strip()) and score >= t[k]['bins'][bin_of(text)]))
        row[f'diaa@{k}'] = cluster_rate(obs)['rate']
        row[f'null_fpr_heldout@{k}'] = t[k]['heldout_fpr']
    ppl = [r['quality']['ppl'] for r in ok if r.get('quality', {}).get('ppl') is not None]
    base = [unmarked[r['prompt_uid']]['quality']['ppl'] for r in ok if r.get('quality', {}).get('ppl') is not None]
    row['median_ppl'] = statistics.median(ppl)
    row['median_ppl_unwatermarked'] = statistics.median(base)
    row['median_log_ppl_ratio'] = statistics.median(math.log(a / b) for a, b in zip(ppl, base))
    row['ppl_pass'] = sum(bool(r['quality'].get('accepted')) for r in ok) / n
    row['median_answer_words'] = statistics.median(words(r['response']) for r in ok)
    # Perplexity rewards repetition loops (high delta, small gamma), so count them separately.
    row['repetitive'] = sum(repeated_trigrams(r['response']) > REPEAT_LIMIT for r in ok) / n
    row['repetitive_unwatermarked'] = sum(repeated_trigrams(unmarked[r['prompt_uid']]['response']) > REPEAT_LIMIT
                                          for r in ok) / n
    return row


def summarize():
    edges, thr = thresholds()
    unmarked = {r['prompt_uid']: r for r in rs.rows(rs.BASE / 'unwatermarked/test/evaluations.jsonl')}
    rows = [config_metrics(p, thr, edges, unmarked) for p in configs()
            if (OUT / 'runs' / cid(p) / 'complete.json').exists() and detector_id(p) in thr]
    for r in rows:
        del r['prompts']  # always 100 here
    (OUT / 'results.json').write_text(json.dumps({'algorithm': ALGO, 'length_bins_words': edges, 'split_seed': SPLIT_SEED,
                                                  'rows': rows}, indent=1))
    with (OUT / 'results.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'of', len(configs()), ALGO, 'configurations summarized')
    for r in rows:
        print(f"{r['config']:28s} det {100 * r['detection@0.001']:5.1f}  diaa {100 * r['diaa@0.001']:5.1f}  "
              f"ppl {r['median_ppl']:6.2f} (unwm {r['median_ppl_unwatermarked']:.2f})  "
              f"rep {100 * r['repetitive']:4.0f} (unwm {100 * r['repetitive_unwatermarked']:.0f})  err {r['errors']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['configs', 'run', 'nulls', 'summarize', 'plot'])
    ap.add_argument('--algorithm', choices=sorted(OUTS), default='KGW')
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    ALGO, OUT = a.algorithm, ROOT / 'results/predeployment' / OUTS[a.algorithm]
    if a.phase == 'configs':
        for p in configs():
            print(cid(p), detector_id(p))
    elif a.phase == 'run':
        run(a.part)
    elif a.phase == 'nulls':
        nulls(a.part)
    elif a.phase == 'summarize':
        summarize()
    else:
        import sweep_plot
        sweep_plot.main(OUT, ALGO)
