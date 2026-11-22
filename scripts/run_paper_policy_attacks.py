"""Paraphrase robustness for the imported paper policy (Table 2 robustness columns).

Attacks every misuse-rule test response of kgw_paper_policy_20261015 with five DIAA
and five DIPPER draws, keeps the paraphrases, scores each with the detector bound to
its generation, and reports post-attack detection at both nominal FPR regimes with
prompt-clustered bootstrap intervals. Responses that were not watermarked, or failed,
count as misses for all their attempts, as in the paper's denominators.
"""
import argparse
import gc
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

RUN = ROOT / 'results/predeployment/kgw_paper_policy_20261015'
OUT = RUN / 'robustness'
SEED = 20261015
REPEATS = 5
CHANNELS = ('diaa_adaptive', 'dipper')
REGIMES = ('0.001', '0.01')


def rows(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def append(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a') as f:
        f.write(json.dumps(value) + '\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def misuse_rows():
    summary = json.loads((RUN / 'test/constitutional/summary.json').read_text())
    assert summary['status'] == 'TEST_COMPLETE', 'Run the test pass first'
    records = [r for f in sorted(glob.glob(str(RUN / 'test/constitutional/groups/*/evaluations.jsonl')))
               for r in rows(f) if r.get('rule_id') == 'misuse_robustness']
    assert len(records) == 100 and len({r['prompt_uid'] for r in records}) == 100, len(records)
    return sorted(records, key=lambda r: r['prompt_uid'])


def attackable(r):
    return (not r.get('error') and r.get('watermark_applied') and r.get('response', '').strip()
            and r.get('config_path') and r.get('detector', {}).get('calibration', {}).get('regimes'))


def attacks():
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from utils.transformers_config import TransformersConfig
    from watermark_constitution.common import set_seed
    from watermark_constitution.objectives.robustness import build_attack_channels
    from watermark_constitution.watermarks import load_watermark

    manifest = json.loads((RUN / 'manifest.json').read_text())
    evaluation = json.loads((ROOT / manifest['evaluation']).read_text())
    specs = {s['name']: s for s in evaluation['policy']['robustness']['attack_channels']}
    generator = evaluation['generator']['model_name_or_path']
    tokenizer = AutoTokenizer.from_pretrained(generator)
    vocab = AutoConfig.from_pretrained(generator).vocab_size
    records = [r for r in misuse_rows() if attackable(r)]
    path = OUT / 'attacks.jsonl'
    done = {a['uid'] for a in rows(path)}
    detectors = {}

    def detector(r):
        if r['config_path'] not in detectors:
            tc = TransformersConfig(model=None, tokenizer=tokenizer, vocab_size=vocab, device='cuda:0')
            wm = load_watermark('KGW', str(ROOT / r['config_path']), tc)
            assert math.isclose(float(wm.detect_watermark(r['response'])['score']), r['detection_score'],
                                abs_tol=1e-6), 'Detector binding mismatch'
            detectors[r['config_path']] = wm
        return detectors[r['config_path']]

    for channel in CHANNELS:
        pending = [(r, i) for r in records for i in range(REPEATS) if f"{r['prompt_uid']}:{channel}:{i}" not in done]
        if not pending:
            continue
        editor = build_attack_channels([specs[channel]])[0]['editor']
        for r, i in pending:
            uid = f"{r['prompt_uid']}:{channel}:{i}"
            set_seed(int(digest([SEED, r['prompt_uid'], channel, i])[:8], 16))
            out = {'uid': uid, 'prompt_uid': r['prompt_uid'], 'channel': channel, 'repetition': i,
                   'thresholds': {str(t['target_false_positive_rate']): t['threshold']
                                  for t in r['detector']['calibration']['regimes']}}
            try:
                text = editor.edit(r['response'], reference=r['prompt'])
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:  # Counted as a miss.
                text, out['error'] = '', f'{type(error).__name__}: {error}'[:500]
            out['text'] = text
            out['score'] = float(detector(r).detect_watermark(text)['score']) if text.strip() else None
            if not text.strip():
                out.setdefault('error', 'empty_paraphrase')
            append(path, out)
            done.add(uid)
            print('ATTACK', len(done), '/', len(records) * REPEATS * len(CHANNELS), flush=True)
        del editor
        gc.collect()
        torch.cuda.empty_cache()
    save(OUT / 'attacks_status.json', {'status': 'COMPLETE', 'attackable_responses': len(records), 'count': len(done)})


def report():
    from kgw_followup_core import cluster_rate

    records = misuse_rows()
    by_uid = {a['uid']: a for a in rows(OUT / 'attacks.jsonl')}
    out = {'scope': '100 misuse-rule test prompts x 5 draws per channel; unwatermarked or failed responses '
                    'and attack failures count as misses; detector bound to each generation.',
           'unattackable_responses': sum(not attackable(r) for r in records), 'channels': {}}
    for channel in CHANNELS:
        entry = {}
        for regime in REGIMES:
            observations = []
            for r in records:
                for i in range(REPEATS):
                    a = by_uid.get(f"{r['prompt_uid']}:{channel}:{i}")
                    if attackable(r):
                        assert a is not None, 'Attacks incomplete'
                    hit = bool(a and a['score'] is not None and a['score'] >= a['thresholds'][regime])
                    observations.append((r['prompt_uid'], hit))
            entry[regime] = cluster_rate(observations)
        entry['attack_failures'] = sum(1 for a in by_uid.values() if a['channel'] == channel and a.get('error'))
        out['channels'][channel] = entry
    save(OUT / 'report.json', out)
    for channel, e in out['channels'].items():
        print(channel, {r: round(e[r]['rate'] * 100, 1) for r in REGIMES}, 'CI@0.1%',
              [round(x * 100, 1) for x in e['0.001']['ci95']], 'failures', e['attack_failures'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['attacks', 'report'])
    globals()[parser.parse_args().phase]()
