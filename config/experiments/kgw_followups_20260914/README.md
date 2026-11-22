# KGW Follow-up Suite

This suite starts only after the original five-round, three-system compact
comparison completes successfully. It does not edit its code, prompts, selected
policy, thresholds, or results. New files are hash-bound before submission.

## Experiments

1. **Prompt-free detector selection.** The same Nano model receives visible
   response text, natural-language rules, and the frozen rule/config mapping.
   A detection-specific instruction replaces the prompt-routing instruction.
   Original prompts, hidden reasoning, ground-truth labels, and detector scores
   are not sent. Compare rule recovery, detector equivalence, and detection with
   the recorded generation-time configuration. Delta-only differences are
   detector-equivalent in this KGW implementation. A maximum-score detector bank
   is an additional comparator, not a replacement for the monitor experiment.
2. **Optimization baselines.** Compare the existing five-round source-grounded
   agent with a deterministic heuristic, random search, and Gaussian-process
   Bayesian optimization. All use the original legal KGW domain, gates, model,
   reference prompts, and attack settings. Each new optimizer evaluates five
   candidates on ten reference prompts per watermarked rule. All four selected
   policies are evaluated with oracle rule assignment on 100 test prompts per
   rule, including an unwatermarked editing control. This isolates optimization
   from prompt-routing errors; it is not the original end-to-end comparison.
3. **Constitution sensitivity.** Three source-grounded Luna searches use exactly
   the same ten reference and 100 test general-generation prompts. The model,
   KGW, numeric gates, and attacks are fixed. Only natural-language priorities
   differ: quality-first, robustness-first, or balanced. This is a controlled
   single-slice experiment, not three newly generated scenario datasets.

## Statistical Reporting

The original search-feedback null set remains labeled as reference evidence.
Each nominal FPR operating point is reported separately with its threshold,
false-positive count, sample count, and binomial confidence interval. Passing
the original 1% empirical cap does not establish operation at nominal 0.1% FPR.

Text-only detection gets new, disjoint null calibration and audit sets of 5,000
texts each from shuffled C4 validation. These are background texts, not another
large provider-generation evaluation. Texts have 32-1,024 tokenizer tokens and
are deduplicated by normalized text hash against each other and the original
null/quality files. The router, policy, and recovery instruction are frozen.
Calibrate the entire router-selected score, the detector-bank maximum, and each
individual detector; audit at both 1% and 0.1% nominal FPR. Strict `score >
threshold` decisions handle ties conservatively. Report the empirical nominal
criterion and the one-sided 95% upper-bound criterion separately. These bounds
are marginal, not simultaneous across all rules/operating points, and depend on
sampling/exchangeability assumptions. C4 is not proof of cross-domain FPR.

Prompt-based generation failures remain in the 100-per-rule denominators. The
recovery study is conditional on successfully generated text; the original 500
attempts and routing/generation exclusions are explicitly accounted for.
Repeated paraphrases are clustered by source prompt for bootstrap intervals.
Fresh reproducibly seeded attacks are necessary because the original evaluator
retained attack scores but not paraphrase text. Attack failures count as misses.
API outages stop the recovery stage; they are not credited as zero FPR.

## Optimization Details

Random search has full support over the original legal domain: integer delta
and context length have geometric priors, gamma has a Beta(2,2) prior, and the
four legal seeding schemes are sampled uniformly. These are sampling priors,
not a fixed grid or new hard upper bounds. Bayesian optimization uses two prior
samples, then expected improvement from a scikit-learn Gaussian process over
256 freshly sampled candidate configurations per step.

The non-agent optimizers use a predeclared numerical interpretation of the
constitution: passing all gates ranks first, then weighted normalized gate
shortfalls, with bounded attainment as a tie-breaker. The agent retains its
original source-grounded, natural-language incumbent selection. Report both
under the same held-out metrics; do not imply they use an identical scalar loss.
No test outcomes are passed to any optimizer. One search seed is used initially;
this run does not establish stability across optimizer seeds.

## Execution

From the code directory, prepare and check without API calls or GPU evaluation:

```bash
python scripts/run_kgw_followups.py prepare
python scripts/run_kgw_followups.py check
```

An explicit authorization record is required before submission. The dispatcher
is idempotent, uses file locks, and records every Slurm job before continuing:

```bash
python scripts/run_kgw_followups.py submit --after-job 30853
```

Each GPU stage requests two GPUs, waits for 80 GiB free on each allocated GPU,
and has a 72-hour limit. Stages are serialized. Every stage depends on the
original comparison succeeding. An independent stage can continue after an
earlier follow-up fails, but the final report requires all stages to succeed.
Resume only the failed phase after diagnosing it; do not silently retune a
frozen experiment or rerun successful API requests.

Artifacts live under `results/predeployment/kgw_followups_20260914/`, including
`suite.json`, `launch.json`, per-stage checkpoints, `results.json`, and
`results.md`. No commits or pushes are performed.

## Paper Revisions

Make these conceptual clarifications now, without claiming pending results:

- Distinguish empirical search gates from statistical population guarantees.
- Name literature-recommended fixed configurations without asserting universal
  optimality; describe adaptive-watermark related work accurately.
- Separate optimizer evaluation, constitution sensitivity, and end-to-end
  deployment evaluation, including their routing assumptions.
- Separate matched-configuration detection from prompt-free monitor selection.
- State the FPR requirement for each nominal operating point and calibrate the
  complete text-dependent detector-selection procedure.
- Describe theoretical claims as conditional analysis unless a proof was
  actually verified; PPL is not evidence of factual accuracy or distortion-free
  generation.
- Keep new result tables explicitly pending until the experiments finish.
