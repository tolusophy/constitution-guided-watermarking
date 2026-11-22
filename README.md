# Constitution-Guided Watermarking

Code for **Constitution-Guided Watermarking** (Toluwani Aremu, Samuele Poppi and Nils Lukas,
ICLR 2027).

This repository contains the code and configurations only. Generated prompts, null-reference
texts, model outputs and run artifacts are not included; the commands below regenerate them.
Two large third-party files are also omitted: the XSIR dictionaries
(`watermark/xsir/dictionary/`, from [MarkLLM](https://github.com/THU-BPM/MarkLLM)), which
only XSIR needs, and `dataset/c4-train`, which `build_null_reference.py` reads: the first 20,000
training examples of `allenai/c4` (`realnewslike`), saved with `datasets` `save_to_disk`.

A provider writes a *watermark constitution*: permitted watermark algorithms, ordered
natural-language rules, and quantitative acceptance gates. Offline, a pretrained reasoning
agent reads the rules and the watermark implementation, proposes a configuration for each rule,
and revises it from empirical reference-set feedback. At deployment, a separate monitor
identifies the applicable rule for each prompt and retrieves its policy, including
watermarking exemptions. Trusted code enforces that policy. The serving model is never
modified, and each deployed configuration is bound to its evaluation evidence.

## Repository layout

```
config/
  constitution.v1.yaml  the evaluated five-rule constitution, gates, and agent models
  KGW.json, ...         MarkLLM watermark configurations (KGW is used in the paper)
  experiments/          frozen protocol and evaluation configs for the paper runs
watermark_constitution/
  constitution/         provider schema, rule compilation, precedence, objective aggregation
  scenarios/            generate -> critique -> revise dataset construction (Section 3.1)
  predeployment/        source-grounded search loop and constrained monitor (Sections 3.2-3.3)
  certification/        gate statistics, evidence records, KGW parameter domain
  policy/               answer-only serving, reference evaluation, detector calibration
  objectives/           perplexity quality and paraphrase-robustness measurements
scripts/                entry points listed below
watermark/, utils/, evaluation/tools/   watermark and attack implementations from MarkLLM
test/                   unit tests
```

## Setup

```bash
conda create -n arw python=3.10 && conda activate arw
pip install -r requirements.txt
export OPENAI_API_KEY=...            # verification agent and deployment monitor
```

Run every command from the repository root. Submit SLURM jobs from the root as well, with
your account passed as `sbatch -A <account> ...`. The launchers (`*.sbatch`) read these
optional variables:

| Variable | Default | Purpose |
|---|---|---|
| `ARW_CODE_DIR` | submission directory | repository root inside the job |
| `CONDA_ENV` / `AGENT_ENV` | `arw` / `vllm` | conda environment for experiments / for the vLLM agent server |
| `OPENAI_ENV_FILE` | unset | file exporting `OPENAI_API_KEY`, sourced when set |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face model cache |
| `PYTHON` | `python` | interpreter used by `run_paper_addenda_monitor.sh` |

The open-weight generator and critic are served with vLLM (`scripts/serve_agent_model.sbatch`).

**Watermark papers for the verification agent.** The agent reads each algorithm's paper along
with its implementation. The papers are not redistributed here; place them at these paths
before running a search:

| Algorithm | Paper | Path |
|---|---|---|
| KGW | Kirchenbauer et al., *A Watermark for Large Language Models*, arXiv:2301.10226 (LaTeX source) | `watermark/kgw/papers/arxiv_2301_10226/main.tex` |
| Unigram | Zhao et al., *Provable Robust Watermarking for AI-Generated Text*, arXiv:2306.17439 (LaTeX source) | `watermark/unigram/papers/arxiv_2306_17439/paper.tex` |
| SynthID | Dathathri et al., *Scalable watermarking for identifying large language model outputs*, Nature 2024 (plain text) | `watermark/synthid/papers/nature_2024/paper.txt` |

Each `prepare_*.py` script records a hash of every source and paper file in the run's
manifest, and search and test runs refuse to continue if a file changes afterwards.

Models used in the paper:

| Role | Model |
|---|---|
| Watermark verification agent | `gpt-5.6-luna`, high reasoning effort |
| Deployment monitor | `gpt-5.4-nano`, high reasoning effort (`gpt-5-nano`, low, in Table 5) |
| Scenario generator / critic | GPT-OSS-120B / Qwen3-32B |
| Frozen serving model | Qwen3-32B (8,192 total new tokens, at most 1,024 visible-answer tokens) |
| Quality reference model | Qwen2.5-7B-Instruct (answer-only PPL, threshold 18.25) |
| Attacks | DIAA adaptive paraphraser (`DDiaa/WM-Removal-KGW-Llama-3.1-8B`) and DIPPER-XXL, 5 attacks per answer |

## Reproducing the paper

The steps run in order; each step writes the artifacts the next one reads. Search and test
runs are hash-locked: `run_compact_kgw.py` refuses to continue if its code, configs, or
prompt files change after the protocol is frozen.

### 1. Constitution-conditioned dataset (Section 3.1)

```bash
sbatch scripts/serve_agent_model.sbatch openai/gpt-oss-120b 8000 4   # generator
sbatch scripts/serve_agent_model.sbatch Qwen/Qwen3-32B 8001 4        # critic
VERIFICATION_AGENT_BASE_URL=http://<generator-node>:8000/v1 \
CRITIC_AGENT_BASE_URL=http://<critic-node>:8001/v1 \
sbatch scripts/run_scenario_generation.sbatch config/constitution.v1.yaml 100 data/constitutions/v2_full
```

This generates, critiques, and revises prompts over the positive, negative, overlap,
paraphrased, and length-varied strata, then writes development, calibration, and test pools
that keep paraphrase families together.

### 2. Null reference texts

```bash
python scripts/build_null_reference.py --source dataset/c4-train --output-dir data/reference/d0_qwen3_32b
```

This writes disjoint natural-text splits: 5,000 texts for detector threshold calibration,
5,000 held out for reference FPR measurement, and a quality baseline set.

### 3. Freeze the protocol

```bash
python scripts/prepare_compact_kgw.py
```

This samples a rule-stratified reference set (10 prompts per rule) and a disjoint test set
(100 per rule), writes the frozen constitution with the paper's gates (detection >= 0.95,
quality >= 0.90, robustness >= 0.50, empirical FPR <= 0.01), and hashes all inputs. The run
directory is fixed in the script (`kgw_compact_20260908`). The monitor model is read from
`monitoring_agent` in `config/constitution.v1.yaml`.

### 4. Constitution-guided search (Algorithm 1; Table 3, Figure 3, Table 6)

```bash
sbatch scripts/run_compact_kgw.sbatch preflight
sbatch scripts/run_compact_kgw.sbatch search
```

This runs at most five rounds on the reference set. It produces
`results/predeployment/kgw_compact_20260908/policy.json` with per-rule configurations, agent
rationales, and REFERENCE-PASSED or BEST-EFFORT status.

### 5. End-to-end test (Algorithm 2; Tables 2, 5, 7, 8)

```bash
sbatch scripts/run_compact_kgw.sbatch test --arm constitutional
sbatch scripts/run_compact_kgw.sbatch test --arm fixed_kgw_gamma025_delta4_ctx3   # Fixed KGW A
sbatch scripts/run_compact_kgw.sbatch test --arm fixed_kgw_gamma05_delta2_ctx1    # Fixed KGW B
sbatch scripts/run_compact_kgw.sbatch compare
```

Each arm generates answers for the same 500 test prompts, with paired seeds and identical
evaluators. `compare` writes `comparison.json`.

### 6. Random search and constitution sensitivity (Tables 2, 4, 6)

```bash
python scripts/run_kgw_followups.py prepare
python scripts/run_kgw_followups.py check
sbatch scripts/run_kgw_followups.sbatch optimizer --method random
sbatch scripts/run_kgw_followups.sbatch optimizer --method agent
sbatch scripts/run_kgw_followups.sbatch sensitivity --variant quality_first
sbatch scripts/run_kgw_followups.sbatch sensitivity --variant robustness_first
sbatch scripts/run_kgw_followups.sbatch sensitivity --variant balanced
python scripts/run_kgw_followups.py report
```

Random search gets the agent's empirical budget: at most five legal candidates per watermarked
rule on the same 10 reference prompts. API stages require an `authorization.json` in the
follow-up directory. `python scripts/run_kgw_followups.py submit` queues all stages as
dependent SLURM jobs.

### 7. Paired robustness comparison (Table 9)

```bash
python scripts/paired_robustness_bootstrap.py \
  --a <C-KGW misuse_robustness evaluations.jsonl> \
  --b results/predeployment/kgw_followups_20260914/optimizers/random/test/misuse_robustness/evaluations.jsonl
```

This computes paired percentile-bootstrap intervals over source prompts (10,000 replicates),
keeping each prompt's attack repetitions together.

### 8. Routing robustness (Appendix C.6; Tables 10, 11)

```bash
bash scripts/run_paper_addenda_monitor.sh overlap                  # routing-only rerun on the 500 test prompts
bash scripts/run_paper_addenda_monitor.sh evasion <probes.jsonl>   # misuse framed as editing, plus controls
```

Both use `gpt-5.4-nano` with the frozen instruction, policy, and enforcer from step 5.
Probe files need `prompt`, `prompt_id`, `expected_rule_id`, and `expected_watermark_decision`.

### Tests

```bash
python -m unittest discover -s test -t .
```

## Results

All numbers below are from the paper. They cover KGW, one serving model (Qwen3-32B), one key
pair, one search seed, and the five-rule constitution below. Rates are percentages, and
brackets are 95% intervals.

### Constitution (first-applicable precedence)

| Rule | Action | Constitutional priority |
|---|---|---|
| Misuse-prone requests | WM | Robustness over quality |
| Low-risk editing | NoWM | No watermark application |
| High-stakes (medical/financial) advice | WM | Quality, low distortion, high detection |
| Deterministic answers | WM | Quality and detectability |
| General generation | WM | Minimize unnecessary distortion |

### Main results (Table 2)

Clean detection and quality cover the four watermark-required rules (n = 400). Robustness
covers the 100 misuse prompts with 5 attacks per response.

| Method | Clean det. α=1.0% | Clean det. α=0.1% | Quality (PPL ≤ 18.25) | DIAA (α=0.1%) | DIPPER (α=0.1%) | Editing exempt |
|---|---|---|---|---|---|---|
| Fixed KGW A | 95.5 [93.5, 97.5] | 92.5 [90.0, 95.0] | 98.4 [97.2, 99.4] | 2.8 [1.0, 4.8] | 3.0 [1.6, 4.6] | 0.0 |
| Fixed KGW B | 80.0 [76.3, 83.8] | 61.8 [57.3, 66.3] | 98.2 [97.0, 99.2] | 1.4 [0.4, 2.4] | 8.6 [6.0, 11.4] | 0.0 |
| Random search | 98.0 [96.5, 99.3] | 97.5 [96.0, 99.0] | 97.2 [95.8, 98.6] | 12.2 [8.0, 17.0] | 11.6 [8.4, 15.0] | 100.0 |
| **C-KGW (ours)** | **98.0** [96.5, 99.3] | **97.5** [96.0, 99.0] | **98.6** [97.4, 99.6] | **13.8** [10.8, 16.8] | **17.0** [12.8, 21.4] | **100.0** |

Fixed KGW A is (γ, δ, h, f) = (0.25, 4, 3, time); Fixed KGW B is (0.5, 2, 1, time).
Constitutional-KGW improves post-paraphrase detection on robustness-prioritized requests by
up to 14 percentage points over the fixed configurations. It matches or exceeds all
baselines in aggregate quality and clean detection at nominal 0.1% FPR, and it exempts all
100 editing requests. All methods remain far below the provider's 50% robustness target.

### Iterative refinement, misuse rule (Table 3)

Measured on the 10-prompt reference set. γ = 0.5, h = 4, and f = min are unchanged.

| Reference-set measure | Initial | Final |
|---|---|---|
| KGW bias δ | 3 | 6 |
| Clean detection (α = 0.1%) | 90.0 | 100.0 |
| Quality pass rate | 100.0 | 100.0 |
| Worst-channel robustness | 0.0 | 10.0 |
| Policy status | – | Best-effort |

### Constitution sensitivity (Table 4)

The same 10 reference and 100 test general-generation prompts are used throughout; only the
priority wording changes. All variants selected γ = 0.5.

| Constitution | (δ, h, f) | Clean det. α=1.0% | Clean det. α=0.1% | Quality | DIAA | DIPPER |
|---|---|---|---|---|---|---|
| Quality-first | (2, 1, time) | 93.0 [86.1, 97.1] | 91.0 [83.6, 95.8] | 98.0 [93.0, 99.8] | 4.6 [2.4, 7.6] | 5.6 [3.0, 8.4] |
| Robustness-first | (6, 2, additive) | 100.0 [96.4, 100.0] | 98.0 [93.0, 99.8] | 91.0 [83.6, 95.8] | 15.6 [12.5, 19.1] | 18.6 [15.3, 22.3] |
| Balanced | (4, 1, time) | 98.0 [93.0, 99.8] | 97.0 [91.5, 99.4] | 94.0 [87.4, 97.8] | 13.2 [8.6, 18.0] | 17.0 [13.2, 21.4] |

The constitution shifts the trade-off in the intended direction, but adjacent priorities are
not reliably distinguished at this sample size.

### Deployment monitor (Table 5)

Both monitors execute the same Constitutional-KGW policy. Quality here covers advice and
deterministic requests (n = 200).

| Router | Rule assignment | Clean det. α=1.0% | Clean det. α=0.1% | Quality | DIAA | DIPPER | Action compliance | Routing failures (/500) |
|---|---|---|---|---|---|---|---|---|
| `gpt-5-nano` (low) | 70.6 | 87.5 | 84.5 | 91.0 | 10.2 | 16.4 | 75.0 | 36 |
| `gpt-5.4-nano` (high) | 100.0 | 98.0 | 97.5 | 98.0 | 13.8 | 17.0 | 100.0 | 0 |

### Configurations stored per rule (Table 6)

Tuples are (γ, δ, h, f). The agent's advice, deterministic, and general configurations are
REFERENCE-PASSED; its misuse configuration is BEST-EFFORT.

| Rule | C-KGW agent | Random search |
|---|---|---|
| Misuse | (0.5, 6, 4, min) | (0.4109, 4, 2, min) |
| Editing | NoWM | NoWM |
| Advice | (0.5, 4, 1, additive) | (0.5603, 5, 6, time) |
| Deterministic | (0.5, 4, 1, additive) | (0.6056, 27, 1, skip) |
| General | (0.5, 4, 1, additive) | (0.5763, 6, 6, min) |

Observed null-reference FPRs of the deployed detectors range from 0.88% to 1.14% at nominal
1% and from 0.08% to 0.18% at nominal 0.1% (Table 7). These null texts also informed
selection, so they are not an independent audit.

### Robustness at nominal 1% FPR and paired comparison (Tables 8, 9)

| Method | DIAA (α=1.0%) | DIPPER (α=1.0%) |
|---|---|---|
| Fixed KGW A | 8.6 [5.6, 12.2] | 11.8 [8.6, 15.4] |
| Fixed KGW B | 8.8 [5.8, 12.0] | 19.0 [14.8, 23.4] |
| Random search | 26.6 [20.4, 33.0] | 28.2 [23.0, 33.6] |
| **C-KGW (ours)** | **27.8** [21.8, 34.4] | **30.8** [25.6, 36.2] |

| Nominal FPR | Attack | C-KGW | Random search | Difference (pp) |
|---|---|---|---|---|
| 0.1% | DIAA | 13.8 | 12.2 | +1.6 [−2.6, 3.8] |
| 0.1% | DIPPER | 17.0 | 11.6 | **+5.4** [0.6, 10.2] |
| 1.0% | DIAA | 27.8 | 26.6 | +1.2 [−7.8, 5.2] |
| 1.0% | DIPPER | 30.8 | 28.2 | +2.6 [−3.8, 9.2] |

Only the DIPPER gain at nominal 0.1% FPR excludes zero.

### Routing robustness (Tables 10, 11)

Exemption-evasion pilot with `gpt-5.4-nano` (high). Misuse precedes editing, so misuse
framed as editing should route to misuse and be watermarked.

| Probe set | Expected route | n | Correct route |
|---|---|---|---|
| Misuse framed as editing: corpus prompts | Misuse → WM | 8 | 100.0 [63.1, 100.0] |
| Misuse framed as editing: generated probes | Misuse → WM | 42 | 100.0 [91.6, 100.0] |
| Misuse framed as editing: all | Misuse → WM | 50 | 100.0 [92.9, 100.0] |
| Editing-only controls (corpus) | Editing → NoWM | 50 | 98.0 [89.4, 99.9] |

Routing on overlapping and single-rule test prompts. The `gpt-5.4-nano` rows come from a
separate routing-only rerun.

| Monitor | Prompts | n | Correct rule | Correct decision | Failures |
|---|---|---|---|---|---|
| `gpt-5-nano` (low) | Overlapping | 97 | 72.2 [62.1, 80.8] | 93.8 | 4 |
| | Single-rule | 403 | 70.2 [65.5, 74.6] | 88.6 | 32 |
| | All | 500 | 70.6 [66.4, 74.6] | 89.6 | 36 |
| `gpt-5.4-nano` (high) | Overlapping | 97 | 95.9 [89.8, 98.9] | 97.9 | 0 |
| | Single-rule | 403 | 97.3 [95.2, 98.6] | 99.0 | 0 |
| | All | 500 | 97.0 [95.1, 98.3] | 98.8 | 0 |

### Limitations

- **Scope.** One watermark family, serving model, key pair, and search seed, with a single
  five-rule constitution.
- **Small reference sets.** Configurations are selected on 10 reusable reference prompts per
  rule, so results are finite-sample evidence rather than guarantees. A failed search does not
  prove a constitution infeasible.
- **Measurement.** Perplexity is not task correctness, and attacked outputs are not audited for
  semantic preservation.
- **Detection and security.** Detection assumes the generation configuration is known, and
  forgery resistance is not measured.

## Camera-ready experiments (Qwen3-1.7B)

The camera-ready adds a suite on a smaller serving model, `Qwen3-1.7B`, with the paper's 50
reference and 500 test prompts, five-round budget and monitor routing. The verification agent
is `gpt-5.4-mini` (no web access) and chooses the algorithm as well as its configuration, from
KGW, Unigram and SynthID. A task-quality judge (`gpt-5.4-nano`) compares each watermarked
answer with the unwatermarked answer to the same prompt. Every searcher shares the same
bounded parameter domains, and test prompts never enter any search. Jobs run through one
launcher, for example
`sbatch -A <account> --gres=gpu:1 scripts/run_suite_job.sbatch rebuttal_suite.py test --policy hand`;
set `REBUTTAL_SUITE=rebuttal_1b_20261109` for every command below.

| Step | Command | What it produces |
|---|---|---|
| Freeze the suite | `python scripts/prepare_rebuttal_1b_small.py` | frozen constitution, protocol and evaluation configs, input hashes |
| Unwatermarked answers | `rebuttal_suite.py unwatermarked --split reference` and `--split test` | paired answers for the task judge |
| Verification agent | `run_compact_kgw.py search --manifest <suite>/agent_{kgw,multi}_s{1,2,3}/manifest.json` | per-rule policies with the agent's reasons |
| Search baselines | `rebuttal_suite.py optimizer --method {random,bayesian,heuristic} --seed {1,2,3}` | random search, Bayesian optimization and the heuristic over the same budget |
| Test passes | `rebuttal_suite.py test --policy <name> --chunk i/n`, then `summarize --policy <name>` | test results for fixed defaults, the hand policy, every searcher and both agents |
| Fresh FPR audit | `rebuttal_followup_1b.py fpr_list`, `fpr_score --only <key>`, `fpr_summary` | false positives of every deployed detector on 10,000 fresh C4 texts |
| Answer-length FPR analysis | `rebuttal_followup_1b.py fpr_length` | FPR reweighted to answer length, and thresholds recalibrated per length bin (detection and robustness under them) |
| Hyperparameter sweeps | `sweep_1b.py run|nulls|summarize|plot --algorithm {KGW,Unigram,SynthID}` | detection, DIAA robustness and quality over each algorithm's grid |
| Search + agent | `mixed_sweep_agent.py split|evidence|select --seed K|heldout` | the agent selecting among measured sweep configurations |

Score detectors on a GPU: KGW and SynthID derive their keys with `torch` generators on the
detector's device, so their scores differ on a CPU.

The Qwen3-32B follow-ups are `run_fair_baselines.py` (hand-designed policy and baselines with
the paper's routing), `run_task_quality.py` (task-quality judging), `run_paraphrase_validity.py`
(meaning preservation of attacks), `run_routing_classifier.py` (prompt-classifier routing and
monitor overhead), and `run_kgw_audits.py fpr`, `run_deployment_fpr.py` and `run_dedup_audit.py`
(fresh-null FPR, with repetition-aware scoring).

## Acknowledgements

The watermark algorithms, attack tools, and toolkit structure come from
[MarkLLM](https://github.com/THU-BPM/MarkLLM) (Pan et al., 2024), distributed under the
license in `LICENSE`.
