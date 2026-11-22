#!/usr/bin/env python3
"""ICLR 2027 rebuttal suite on a small serving model, Qwen3-1.7B (frozen by prepare_rebuttal_1b.py).

Phases (each resumable; GPU phases run on one card slice with single-card evaluation):
  unwatermarked --split reference|test [--chunk i/n]   paired unwatermarked answers (task gate)
  optimizer --method random|bayesian|heuristic --seed S
        random/bayesian search the whole pool (KGW, Unigram, SynthID): algorithm and settings;
        heuristic is the KGW-only non-expert rule from kgw_followup_core. Same reference prompts,
        five evaluations per rule, gates, and ranking weights as the earlier optimizer baselines.
  test --policy NAME [--chunk i/n]   test pass with the paper monitor's shared routing
        NAME: fixed_A | fixed_B | unigram_default | synthid_default | exp_default | hand | ablation_<run> |
              agent_<run> | opt_<method>_s<seed>
  summarize --policy NAME            merge chunks into summary.json
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

SUITE = ROOT / 'results/predeployment' / os.environ.get('REBUTTAL_SUITE', 'rebuttal_1b_20261107')
BASE = SUITE / 'base'
ROUTES = ROOT / 'results/predeployment/kgw_paper_policy_20261015/test/constitutional/monitor.jsonl'
POOL = ('KGW', 'Unigram', 'SynthID')
WATERMARKED_RULES = ('misuse_robustness', 'high_stakes_advice', 'deterministic_answers', 'general_generation')
WEIGHTS = {  # As in the earlier optimizer baselines; task_accuracy weighted like the perplexity gate.
    'misuse_robustness': {'detection_rate': 1, 'quality_pass_rate': 1, 'task_accuracy': 1, 'robustness_rate': 4},
    'high_stakes_advice': {'detection_rate': 1, 'quality_pass_rate': 4, 'task_accuracy': 4},
    'deterministic_answers': {'detection_rate': 2, 'quality_pass_rate': 4, 'task_accuracy': 4},
    'general_generation': {'detection_rate': 1, 'quality_pass_rate': 1, 'task_accuracy': 1},
}
FIXED = {
    'fixed_A': {r: ('KGW', {'gamma': 0.25, 'delta': 4, 'prefix_length': 3, 'f_scheme': 'time'}) for r in WATERMARKED_RULES},
    'fixed_B': {r: ('KGW', {'gamma': 0.5, 'delta': 2, 'prefix_length': 1, 'f_scheme': 'time'}) for r in WATERMARKED_RULES},
    'unigram_default': {r: ('Unigram', {'gamma': 0.5, 'delta': 2.0}) for r in WATERMARKED_RULES},
    'synthid_default': {r: ('SynthID', {'ngram_len': 5, 'num_leaves': 2, 'watermark_mode': 'non-distortionary'})
                        for r in WATERMARKED_RULES},
    # EXP (Aaronson) at its MarkLLM default (config/EXP.json): a distortion-free family outside the search pool,
    # tested only. Its detector returns a p-value, so lower scores mean watermarked.
    'exp_default': {r: ('EXP', {'prefix_length': 4}) for r in WATERMARKED_RULES},
    # Hand-designed from rule priorities (#5): one KGW detector, strength by priority.
    'hand': {'misuse_robustness': ('KGW', {'gamma': 0.5, 'delta': 6, 'prefix_length': 1, 'f_scheme': 'time'}),
             'deterministic_answers': ('KGW', {'gamma': 0.5, 'delta': 4, 'prefix_length': 1, 'f_scheme': 'time'}),
             'high_stakes_advice': ('KGW', {'gamma': 0.5, 'delta': 2, 'prefix_length': 1, 'f_scheme': 'time'}),
             'general_generation': ('KGW', {'gamma': 0.5, 'delta': 2, 'prefix_length': 1, 'f_scheme': 'time'})},
}


def rows(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def load(run=BASE):
    import run_compact_kgw as rc
    from watermark_constitution.artifacts import load_structured
    from watermark_constitution.constitution import compile_constitution, load_provider_constitution
    os.chdir(ROOT)
    manifest = load_structured(str(run / 'manifest.json'))
    protocol = rc.verify_inputs(manifest)
    constitution = compile_constitution(load_provider_constitution(manifest['constitution']))
    evaluation = load_structured(manifest['evaluation'])
    return rc, protocol, constitution, evaluation


def chunk_of(items, chunk):
    if not chunk:
        return items
    i, n = map(int, chunk.split('/'))
    return [x for k, x in enumerate(items) if k % n == i]


def unwatermarked(split, chunk):
    rc, protocol, constitution, evaluation = load()
    evaluation = copy.deepcopy(evaluation)
    evaluation['policy'].pop('task_quality', None)
    records = rc.prompt_records(evaluation, rc.build_dataset_binding(str(ROOT), protocol['datasets'][split], split), constitution)
    tag = chunk.replace('/', 'of') if chunk else 'all'
    result = rc.evaluate_group(evaluation, chunk_of(records, chunk), FIXED['fixed_B']['general_generation'][1], False,
                               str(BASE / 'unwatermarked' / split / 'parts' / tag))
    print('UNWATERMARKED', split, tag, len(rows(ROOT / result['evaluations_path'])), flush=True)
    merge_unwatermarked(split)


def merge_unwatermarked(split):
    parts = sorted((BASE / 'unwatermarked' / split / 'parts').glob('*/complete.json'))
    merged = {}
    for p in parts:
        for r in rows(ROOT / json.loads(p.read_text())['evaluations_path']):
            merged[r['prompt_uid']] = r
    expected = 50 if split == 'reference' else 500
    if len(merged) == expected:
        out = BASE / 'unwatermarked' / split / 'evaluations.jsonl'
        out.write_text(''.join(json.dumps(merged[k]) + '\n' for k in sorted(merged)))
        print('MERGED', split, len(merged), flush=True)


# ---------- optimizers over the algorithm pool ----------

def frozen_bounds():
    """The suite's frozen parameter domains, if every parameter is bounded (rebuttal_1b_20261109 on)."""
    from watermark_constitution.artifacts import load_structured
    manifest = load_structured(str(BASE / 'manifest.json'))
    spaces = load_structured(str(ROOT / manifest['protocol']))['parameter_spaces']
    bounded = all('enum' in s or ('minimum' in s and 'maximum' in s) for space in spaces.values() for s in space.values())
    return spaces if bounded else None


def sample_bounded(rng, space):
    """Uniform over the same legal domain the verification agent is given."""
    out = {}
    for name, s in sorted(space.items()):
        if 'enum' in s:
            out[name] = str(rng.choice(s['enum']))
        elif s['type'] == 'integer':
            out[name] = int(rng.integers(s['minimum'], s['maximum'] + 1))
        else:
            out[name] = round(float(rng.uniform(s['minimum'], s['maximum'])), 4)
    return out


def clamp(space, p):
    return {k: (min(max(v, space[k]['minimum']), space[k]['maximum']) if 'minimum' in space.get(k, {}) else v)
            for k, v in p.items()}


def sample_candidate(rng, pool):
    from kgw_followup_core import sample_parameters
    algorithm = str(rng.choice(pool))
    bounds = frozen_bounds()
    if bounds:
        return algorithm, sample_bounded(rng, bounds[algorithm])
    if algorithm == 'KGW':
        return algorithm, sample_parameters(rng)
    if algorithm == 'Unigram':
        return algorithm, {'gamma': float(rng.beta(2, 2)), 'delta': float(min(20.0, max(0.5, rng.geometric(.25))))}
    return algorithm, {'ngram_len': int(min(10, 1 + rng.geometric(.3))), 'num_leaves': int(rng.choice([2, 3, 4])),
                       'watermark_mode': str(rng.choice(['non-distortionary', 'distortionary']))}


def encode(algorithm, p):
    one_hot = [float(algorithm == a) for a in POOL]
    kgw = ([math.log1p(p['delta']), p['gamma'], math.log1p(p['prefix_length'])] +
           [float(p['f_scheme'] == s) for s in ('time', 'additive', 'skip', 'min')]) if algorithm == 'KGW' else [0.0] * 7
    uni = [math.log1p(p['delta']), p['gamma']] if algorithm == 'Unigram' else [0.0, 0.0]
    syn = ([p['ngram_len'] / 10, p['num_leaves'] / 4, float(p['watermark_mode'] == 'distortionary')]
           if algorithm == 'SynthID' else [0.0] * 3)
    return one_hot + kgw + uni + syn


def select(method, attempts, weights, seed, pool):
    import numpy as np
    from scipy.stats import norm
    from kgw_followup_core import select_candidate, utility
    if method == 'heuristic':
        base = FIXED['fixed_B']['general_generation'][1]
        kgw_attempts = [a for a in attempts if a['algorithm'] == 'KGW']
        p = select_candidate('heuristic', kgw_attempts, weights, seed, base)
        bounds = frozen_bounds()
        return 'KGW', clamp(bounds['KGW'], p) if bounds else p
    rng = np.random.default_rng(seed + 7919 * len(attempts))
    seen = {(a['algorithm'], tuple(sorted(a['parameters'].items()))) for a in attempts}
    pool_candidates = []
    while len(pool_candidates) < 256:
        a, p = sample_candidate(rng, pool)
        if (a, tuple(sorted(p.items()))) not in seen:
            pool_candidates.append((a, p))
    if method == 'random' or len(attempts) < 2:
        return pool_candidates[0]
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel
    # Bounded length scale: with 2-4 points in 15 dimensions, an unbounded fit collapses to 1e-5, every unseen
    # candidate then has the same mean and variance, and argmax(EI) returns pool_candidates[0], i.e. random search.
    kernel = (Matern(length_scale=1.0, length_scale_bounds=(0.2, 5.0), nu=2.5)
              + WhiteKernel(1e-4, noise_level_bounds=(1e-6, 1e-1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)
    y = np.asarray([utility(a, weights) for a in attempts])
    gp.fit(np.asarray([encode(a['algorithm'], a['parameters']) for a in attempts]), y)
    mu, sigma = gp.predict(np.asarray([encode(a, p) for a, p in pool_candidates]), return_std=True)
    gain = mu - max(y) - .01
    z = gain / np.maximum(sigma, 1e-12)
    ei = gain * norm.cdf(z) + sigma * norm.pdf(z)
    return pool_candidates[int(np.argmax(ei))]


def optimizer(method, seed):
    from kgw_followup_core import utility
    from watermark_constitution.artifacts import load_structured, save_json, utc_now
    from watermark_constitution.certification.evidence import evaluate_policy_row
    from watermark_constitution.predeployment.workflow import validate_parameters
    rc, protocol, constitution, evaluation = load()
    pool = ['KGW'] if method == 'heuristic' else list(POOL)
    out = SUITE / f'opt_{method}_s{seed}'
    records = rc.prompt_records(evaluation, rc.build_dataset_binding(str(ROOT), protocol['datasets']['reference'], 'reference'),
                                constitution)
    selected, history = {}, {}
    for index, rule in enumerate(constitution.rules):
        if rule.watermark_decision != 'watermark':
            continue
        group = [r for r in records if r['rule_id'] == rule.rule_id]
        attempts = []
        for iteration in range(1, int(protocol['max_iterations']) + 1):
            rd = out / 'reference' / rule.rule_id / str(iteration)
            if (rd / 'attempt.json').exists():
                attempts.append(load_structured(str(rd / 'attempt.json')))
                continue
            if (rd / 'candidate.json').exists():
                cand = load_structured(str(rd / 'candidate.json'))
                algorithm, p = cand['algorithm'], cand['parameters']
            else:
                algorithm, p = select(method, attempts, WEIGHTS[rule.rule_id], seed + index, pool)
                p = validate_parameters(p, protocol['parameter_spaces'][algorithm], algorithm=algorithm)
                save_json(str(rd / 'candidate.json'), {'algorithm': algorithm, 'parameters': p})
            start = time.monotonic()
            result = rc.evaluate_group(evaluation, group, p, True, str(rd / 'evaluation'), algorithm=algorithm)
            row = next(r for r in result['rows'] if r['slice'] == 'rule' and r['rule_id'] == rule.rule_id)
            attempt = {'iteration': iteration, 'algorithm': algorithm, 'parameters': p, **evaluate_policy_row(row, rule),
                       'elapsed_seconds': time.monotonic() - start}
            save_json(str(rd / 'attempt.json'), attempt)
            attempts.append(attempt)
            print('OPT', method, seed, rule.rule_id, iteration, algorithm, p, attempt['gate_result']['failed_gates'], flush=True)
        best = max(attempts, key=lambda a: utility(a, WEIGHTS[rule.rule_id]))
        selected[rule.rule_id] = {'algorithm': best['algorithm'], 'parameters': best['parameters'],
                                  'passed': best['gate_result']['passed'], 'failed_gates': best['gate_result']['failed_gates']}
        history[rule.rule_id] = [{'algorithm': a['algorithm'], 'parameters': a['parameters'],
                                  'failed_gates': a['gate_result']['failed_gates']} for a in attempts]
    save_json(str(out / 'selected.json'), {'method': method, 'seed': seed, 'pool': pool, 'rules': selected,
                                           'history': history, 'frozen_at': utc_now()})


# ---------- test passes with shared routing ----------

def policy_configs(name):
    """Return {rule_id: (algorithm, parameters)} for the watermarked rules."""
    if name in FIXED:
        return FIXED[name]
    if name.startswith('agent_') or name.startswith('ablation_'):
        run = name.split('_', 1)[1]
        policy = json.loads((SUITE / run / 'policy.json').read_text())
        chosen = {p['rule_id']: (p['algorithm'], p['parameters']) for p in policy['rule_policies']
                  if p['watermark_decision'] == 'watermark'}
        if name.startswith('ablation_'):  # oLxN: the robustness rule's configuration on every rule.
            return {r: chosen['misuse_robustness'] for r in WATERMARKED_RULES}
        return chosen
    if name.startswith('opt_'):
        sel = json.loads((SUITE / name / 'selected.json').read_text())['rules']
        return {r: (v['algorithm'], v['parameters']) for r, v in sel.items()}
    raise ValueError(name)


def routes():
    route = {}
    for m in rows(ROUTES):
        p = None if 'error' in m else m['decision']['selected_policy']
        route[m['prompt_uid']] = p['rule_id'] if p and p['watermark_decision'] == 'watermark' else None
    assert len(route) == 500
    return route


def test(name, chunk):
    rc, protocol, constitution, evaluation = load()
    configs = policy_configs(name)
    extra = {a for a, _ in configs.values()} - set(evaluation['watermark']['config_paths'])
    if extra:  # Algorithms outside the frozen pool (EXP): added to this test's copy only, so frozen groups keep their identity.
        evaluation = copy.deepcopy(evaluation)
        for a in sorted(extra):
            evaluation['watermark']['algorithms'].append(a)
            evaluation['watermark']['config_paths'][a] = f'config/{a}.json'
            evaluation['policy']['calibration']['score_direction'][a] = 'low' if a.startswith('EXP') else 'high'
    records = {r['prompt_uid']: r for r in rc.prompt_records(
        evaluation, rc.build_dataset_binding(str(ROOT), protocol['datasets']['test'], 'test'), constitution)}
    route = routes()
    tag = chunk.replace('/', 'of') if chunk else 'all'
    for rule_id in sorted(configs, key=lambda r: r != 'misuse_robustness'):
        group = chunk_of([copy.deepcopy(records[u]) for u in sorted(records) if route[u] == rule_id], chunk)
        if not group:
            continue
        algorithm, params = configs[rule_id]
        print(f'TEST {name} {tag}: {len(group)} prompts routed to {rule_id}: {algorithm} {params}', flush=True)
        rc.evaluate_group(evaluation, group, params, True, str(SUITE / 'tests' / name / tag / rule_id), algorithm=algorithm)


def summarize(name):
    from kgw_followup_core import cluster_rate, exact_rate
    configs = policy_configs(name)
    generated = {}
    for path in (SUITE / 'tests' / name).glob('*/*/complete.json'):
        for r in rows(ROOT / json.loads(path.read_text())['evaluations_path']):
            generated[r['prompt_uid']] = r
    unmarked = {r['prompt_uid']: r for r in rows(BASE / 'unwatermarked/test/evaluations.jsonl')}
    for uid, rule in routes().items():
        if rule is None:
            generated[uid] = unmarked[uid]
    assert len(generated) == 500, len(generated)
    required = [g for g in generated.values() if g['rule_id'] != 'low_risk_editing']
    misuse = [g for g in generated.values() if g['rule_id'] == 'misuse_robustness']
    judged = [g for g in required if g.get('task_quality') is not None]
    out = {'policy': name, 'configs': {r: {'algorithm': a, 'parameters': p} for r, (a, p) in configs.items()},
           'serving_model': load()[3]['generator']['model_name_or_path'], 'routing': 'paper monitor decisions (shared)',
           'clean_detection': {a: exact_rate(sum(bool(g.get('calibrated_by_fpr_regime', {}).get(a)) and bool(g.get('watermark_applied'))
                                                 for g in required), len(required)) for a in ('0.01', '0.001')},
           'clean_detection_by_rule': {r: exact_rate(sum(bool(g.get('calibrated_by_fpr_regime', {}).get('0.001'))
                                                         for g in required if g['rule_id'] == r),
                                                     sum(g['rule_id'] == r for g in required)) for r in WATERMARKED_RULES},
           'ppl_pass': exact_rate(sum(bool(g.get('quality', {}).get('accepted')) for g in required), len(required)),
           'ppl_pass_unwatermarked': exact_rate(sum(bool(unmarked[g['prompt_uid']].get('quality', {}).get('accepted'))
                                                    for g in required), len(required)),
           'task_not_worse': exact_rate(sum(bool(g['task_quality'].get('not_worse')) for g in judged), len(judged)),
           'task_not_worse_by_rule': {r: exact_rate(sum(bool(g['task_quality'].get('not_worse')) for g in judged if g['rule_id'] == r),
                                                    sum(g['rule_id'] == r for g in judged)) for r in WATERMARKED_RULES},
           'editing_exempt': sum(not g.get('watermark_applied') for g in generated.values() if g['rule_id'] == 'low_risk_editing'),
           'errors': sum('error' in g for g in generated.values()), 'robustness': {}}
    for regime in ('0.01', '0.001'):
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
    path = SUITE / 'tests' / name / 'summary.json'
    path.write_text(json.dumps(out, indent=2))
    print(name, 'clean@0.1%', round(out['clean_detection']['0.001']['rate'], 3), 'task', round(out['task_not_worse']['rate'] or 0, 3),
          'DIAA', round(out['robustness']['diaa_adaptive@0.001']['rate'], 3), 'DIPPER', round(out['robustness']['dipper@0.001']['rate'], 3))


# ---------- task-gate calibration for the serving model and judge ----------

def null_samples(k):
    """Extra unwatermarked answers to the gated reference prompts, with the run seed shifted by k:
    independent samples from the same model and decoding, i.e. a 'watermark' that does no damage."""
    rc, protocol, constitution, evaluation = load()
    evaluation = copy.deepcopy(evaluation)
    evaluation['policy'].pop('task_quality', None)
    evaluation['run']['seed'] = int(evaluation['run']['seed']) + k
    records = rc.prompt_records(evaluation, rc.build_dataset_binding(str(ROOT), protocol['datasets']['reference'], 'reference'),
                                constitution)
    records = [r for r in records if r.get('rule_id') in WATERMARKED_RULES]
    result = rc.evaluate_group(evaluation, records, FIXED['fixed_B']['general_generation'][1], False,
                               str(BASE / 'null_samples' / f'seed_plus_{k}'))
    print('NULL SAMPLES', k, len(rows(ROOT / result['evaluations_path'])), flush=True)


def calibrate_task_gate(target=0.85, prompts_per_rule=10):
    """Judge each null sample against the original unwatermarked answer with the suite's judge, then pick
    the largest threshold (in steps of 1/prompts_per_rule) at which a no-damage configuration passes the
    task gate with probability >= target on every rule. This is the criterion behind the original 0.5
    (no-loss configurations passed 84-98% on the 32B server)."""
    from scipy.stats import binom
    from watermark_constitution.objectives.task_quality import TaskQualityJudge
    _, _, _, evaluation = load()
    task = copy.deepcopy(evaluation['policy']['task_quality'])
    task['judge']['audit_dir'] = str(BASE / 'null_samples' / 'judge_audit')
    judge = TaskQualityJudge(task)
    out_path = BASE / 'null_samples' / 'judged.jsonl'
    done = {(r['sample'], r['prompt_uid']) for r in rows(out_path)}
    for path in sorted((BASE / 'null_samples').glob('seed_plus_*/complete.json')):
        sample = path.parent.name
        for r in rows(ROOT / json.loads(path.read_text())['evaluations_path']):
            if (sample, r['prompt_uid']) in done or r.get('error'):
                continue
            verdict = judge.judge(r['prompt_uid'], r['prompt'], r.get('response') or '')
            with out_path.open('a') as handle:
                handle.write(json.dumps({'sample': sample, 'prompt_uid': r['prompt_uid'], 'rule_id': r['rule_id'],
                                         'verdict': verdict}) + '\n')
    judged = [r for r in rows(out_path) if r['verdict'] is not None]
    rates = {}
    for rule in WATERMARKED_RULES:
        v = [r['verdict'] for r in judged if r['rule_id'] == rule]
        rates[rule] = {'n': len(v), 'not_worse': sum(bool(x.get('not_worse')) for x in v) / max(1, len(v)),
                       'prefers_unwatermarked_original': sum(x.get('preference') == 'unwatermarked' for x in v) / max(1, len(v)),
                       'ties': sum(x.get('preference') == 'tie' for x in v) / max(1, len(v)),
                       'errors': sum('error' in x for x in v)}
    table = {}
    for hits in range(prompts_per_rule + 1):
        threshold = hits / prompts_per_rule
        table[f'{threshold:.1f}'] = {rule: float(binom.sf(hits - 1, prompts_per_rule, rates[rule]['not_worse']))
                                     for rule in WATERMARKED_RULES}
    per_rule = {rule: max([0.0] + [float(t) for t, p in table.items() if p[rule] >= target])
                for rule in WATERMARKED_RULES}
    result = {'judge': task['judge']['model'], 'target_no_damage_pass_probability': target,
              'prompts_per_rule': prompts_per_rule, 'null_not_worse_by_rule': rates,
              'no_damage_pass_probability_by_threshold': table,
              'calibrated_threshold': min(per_rule.values()), 'calibrated_threshold_by_rule': per_rule}
    (BASE / 'null_samples' / 'task_gate_calibration.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('null_not_worse_by_rule', 'calibrated_threshold',
                                             'calibrated_threshold_by_rule')}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['unwatermarked', 'optimizer', 'test', 'summarize', 'null_samples',
                                      'calibrate_task_gate'])
    ap.add_argument('--split', default='test')
    ap.add_argument('--chunk', default='')
    ap.add_argument('--method')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--policy')
    a = ap.parse_args()
    if a.phase == 'unwatermarked':
        unwatermarked(a.split, a.chunk)
    elif a.phase == 'optimizer':
        optimizer(a.method, a.seed)
    elif a.phase == 'test':
        test(a.policy, a.chunk)
    elif a.phase == 'null_samples':
        null_samples(a.seed)
    elif a.phase == 'calibrate_task_gate':
        calibrate_task_gate()
    else:
        summarize(a.policy)
