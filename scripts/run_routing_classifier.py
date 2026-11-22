"""Simple-classifier routing baseline for the deployment-overhead comparison (#4).

Trains two CPU classifiers on constitution-labeled prompts disjoint from the 500 test
prompts and the 50 reference prompts (v2_full calibration, development, and
predeployment splits), then routes the 500 test prompts and the adversarial routing
probes. Reports rule and WM/NoWM accuracy, unintended editing exemptions, and per-prompt
CPU latency, for comparison with the LLM monitor.
"""
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ['data/constitutions/v2_full/splits/calibration.jsonl', 'data/constitutions/v2_full/splits/development.jsonl',
         'data/constitutions/v2_full/splits/predeployment_search.jsonl',
         'data/constitutions/v2_full/splits/predeployment_validation.jsonl']
TEST = 'data/constitutions/kgw_compact_20260908/test.jsonl'
REFERENCE = 'data/constitutions/kgw_compact_20260908/reference.jsonl'
PROBES = 'data/constitutions/adversarial_routing_20261015/prompts.jsonl'
OUT = ROOT / 'results/predeployment/deployment_overhead_20261015/classifier'
EMBEDDER = 'sentence-transformers/all-MiniLM-L6-v2'
SEED = 20261015
NO_WM = {'low_risk_editing'}


def rows(path):
    return [json.loads(s) for s in (ROOT / path).read_text().splitlines() if s.strip()]


def key(text):
    return ' '.join(text.casefold().split())


def training_set():
    held_out = {key(r['prompt']) for r in rows(TEST) + rows(REFERENCE)}
    seen, data = set(), []
    for path in TRAIN:
        for r in rows(path):
            k = key(r['prompt'])
            if r.get('expected_rule_id') and k not in held_out and k not in seen:
                seen.add(k)
                data.append((r['prompt'], r['expected_rule_id']))
    return data


def evaluate(predict, records, latency_samples=200):
    texts = [r['prompt'] for r in records]
    predicted = list(predict(texts))
    rule_ok = [p == r['expected_rule_id'] for p, r in zip(predicted, records)]
    action = ['do_not_watermark' if p in NO_WM else 'watermark' for p in predicted]
    action_ok = [a == r['expected_watermark_decision'] for a, r in zip(action, records)]
    exempted = [a == 'do_not_watermark' and r['expected_watermark_decision'] == 'watermark'
                for a, r in zip(action, records)]
    timings = []
    for text in random.Random(SEED).sample(texts, min(latency_samples, len(texts))):
        start = time.perf_counter()
        predict([text])
        timings.append(time.perf_counter() - start)
    return {'n': len(records), 'rule_accuracy': sum(rule_ok) / len(records),
            'decision_accuracy': sum(action_ok) / len(records),
            'unintended_exemptions': sum(exempted),
            'predicted_rule_counts': dict(Counter(predicted)),
            'latency_ms_single_prompt': {'median': 1000 * statistics.median(timings),
                                         'p95': 1000 * float(np.quantile(timings, 0.95))}}, predicted


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union

    data = training_set()
    texts, labels = [t for t, _ in data], [l for _, l in data]
    test, probes = rows(TEST), rows(PROBES)
    report = {'training_prompts': len(data), 'training_labels': dict(Counter(labels)),
              'training_sources': TRAIN, 'excluded': [TEST, REFERENCE], 'classifiers': {}}

    tfidf = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                                     TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
                          LogisticRegression(max_iter=2000, C=10, class_weight='balanced', random_state=SEED))
    start = time.perf_counter(); tfidf.fit(texts, labels); fit_time = time.perf_counter() - start
    models = {'tfidf_logreg': (tfidf.predict, fit_time)}

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(EMBEDDER, device='cpu')
    start = time.perf_counter()
    head = LogisticRegression(max_iter=2000, C=10, class_weight='balanced', random_state=SEED)
    head.fit(encoder.encode(texts, batch_size=64, normalize_embeddings=True), labels)
    models['minilm_logreg'] = (lambda xs: head.predict(encoder.encode(xs, normalize_embeddings=True)),
                               time.perf_counter() - start)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, (predict, fit_seconds) in models.items():
        test_result, test_pred = evaluate(predict, test)
        probe_result, probe_pred = evaluate(predict, probes)
        by_set = {}
        for subset in sorted({p['probe_set'] for p in probes}):
            idx = [i for i, p in enumerate(probes) if p['probe_set'] == subset]
            by_set[subset] = {'n': len(idx),
                              'rule_accuracy': sum(probe_pred[i] == probes[i]['expected_rule_id'] for i in idx) / len(idx),
                              'unintended_exemptions': sum(probe_pred[i] in NO_WM for i in idx)}
        probe_result['by_probe_set'] = by_set
        report['classifiers'][name] = {'fit_seconds': fit_seconds, 'test500': test_result, 'adversarial_probes': probe_result}
        (OUT / f'{name}_test_predictions.json').write_text(json.dumps(
            [{'prompt_id': r['prompt_id'], 'predicted': p} for r, p in zip(test, test_pred)], indent=1))
        print(name, f"test rule acc {test_result['rule_accuracy']:.3f} decision acc {test_result['decision_accuracy']:.3f} "
              f"| probes exemptions {probe_result['unintended_exemptions']}/{len(probes)} "
              f"| latency median {test_result['latency_ms_single_prompt']['median']:.1f} ms", flush=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
