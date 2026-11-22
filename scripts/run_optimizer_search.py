"""Optimizer baselines (#7 Bayesian optimization, #10 seeds) under C-KGW v2's protocol.

Same 10 reference prompts per rule, five evaluations per rule, gates (including the judged
task_accuracy gate), repetition-aware detection, and single-card evaluation as C-KGW v2.
Candidate selection and ranking reuse kgw_followup_core (random: seeded prior samples;
bayesian: two prior samples, then GP expected improvement over 256 prior candidates).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

RUN = ROOT / 'results/predeployment/kgw_ckgw_v2_20261022'
WEIGHTS = {  # kgw_followups_20260914 weights; task_accuracy weighted like the perplexity gate.
    'misuse_robustness': {'detection_rate': 1, 'quality_pass_rate': 1, 'task_accuracy': 1, 'robustness_rate': 4},
    'high_stakes_advice': {'detection_rate': 1, 'quality_pass_rate': 4, 'task_accuracy': 4},
    'deterministic_answers': {'detection_rate': 2, 'quality_pass_rate': 4, 'task_accuracy': 4},
    'general_generation': {'detection_rate': 1, 'quality_pass_rate': 1, 'task_accuracy': 1},
}


def main():
    import os
    from kgw_followup_core import select_candidate, utility
    from run_compact_kgw import build_dataset_binding, evaluate_group, prompt_records, verify_inputs
    from watermark_constitution.artifacts import load_structured, save_json, utc_now
    from watermark_constitution.certification.evidence import evaluate_policy_row
    from watermark_constitution.constitution import compile_constitution, load_provider_constitution
    from watermark_constitution.predeployment.workflow import validate_parameters

    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['random', 'bayesian', 'heuristic'], required=True)
    parser.add_argument('--seed', type=int, default=20261022)
    args = parser.parse_args()
    os.chdir(ROOT)
    out = ROOT / f'results/predeployment/optimizers_20261022/{args.method}_seed{args.seed}'
    manifest = load_structured(str(RUN / 'manifest.json'))
    protocol = verify_inputs(manifest)
    constitution = compile_constitution(load_provider_constitution(manifest['constitution']))
    evaluation = load_structured(manifest['evaluation'])
    records = prompt_records(evaluation, build_dataset_binding(str(ROOT), protocol['datasets']['reference'], 'reference'),
                             constitution)
    base = protocol['fixed_baselines'][1]['parameters']
    selected, history = {}, {}
    for index, rule in enumerate(constitution.rules):
        if rule.watermark_decision != 'watermark':
            continue
        group = [r for r in records if r['rule_id'] == rule.rule_id]
        assert len(group) == 10
        attempts = []
        for iteration in range(1, int(protocol['max_iterations']) + 1):
            rd = out / 'reference' / rule.rule_id / str(iteration)
            done = rd / 'attempt.json'
            if done.exists():
                attempts.append(load_structured(str(done)))
                continue
            candidate = rd / 'candidate.json'
            if candidate.exists():
                p = load_structured(str(candidate))
            else:
                p = select_candidate(args.method, attempts, WEIGHTS[rule.rule_id], args.seed + index, base)
                p = validate_parameters(p, protocol['parameter_spaces']['KGW'], algorithm='KGW')
                save_json(str(candidate), p)
            start = time.monotonic()
            result = evaluate_group(evaluation, group, p, True, str(rd / 'evaluation'))
            row = next(r for r in result['rows'] if r['slice'] == 'rule' and r['rule_id'] == rule.rule_id)
            attempt = {'iteration': iteration, 'parameters': p, **evaluate_policy_row(row, rule),
                       'elapsed_seconds': time.monotonic() - start}
            save_json(str(done), attempt)
            attempts.append(attempt)
            print('OPTIMIZER', args.method, args.seed, rule.rule_id, iteration, p, attempt['gate_result']['failed_gates'], flush=True)
        best = max(attempts, key=lambda a: utility(a, WEIGHTS[rule.rule_id]))
        selected[rule.rule_id] = best['parameters']
        history[rule.rule_id] = [{'parameters': a['parameters'], 'passed': a['gate_result']['passed'],
                                  'failed_gates': a['gate_result']['failed_gates']} for a in attempts]
    save_json(str(out / 'selected.json'), {'method': args.method, 'seed': args.seed, 'parameters': selected,
                                           'history': history, 'weights': WEIGHTS, 'frozen_at': utc_now()})
    print('SELECTED', json.dumps(selected), flush=True)


if __name__ == '__main__':
    main()
