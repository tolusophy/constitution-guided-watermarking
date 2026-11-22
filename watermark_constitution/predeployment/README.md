# Source-grounded predeployment

This workflow keeps watermark selection and held-out evaluation separate:

1. Bind the natural-language constitution, watermark source/config files, legal parameter
   domains, reference split, untouched test split, and fixed baselines.
2. Ask the verification agent to inspect the bundled source and propose one configuration per
   unresolved watermarked rule. Every proposal includes source-line citations and an ordered
   interpretation of that rule's gates.
3. Evaluate only on the bound reference split. A rule is frozen only when every active gate
   passes. Failed measurements return to the same agent for diagnosis and source-grounded
   revision; deterministic code checks legality and artifact bindings but does not rank quality.
4. After eight iterations, export passing configurations and clearly labeled best-effort
   incumbents. Best-effort rules require a provider deployment decision.
5. Only then create the held-out test plan comparing the constitutional policy with the two fixed
   KGW baselines. Test outcomes cannot update configuration selection.

Initialize the immutable workflow state:

```bash
python scripts/predeployment_workflow.py init \
  --constitution config/constitution.v1.yaml \
  --protocol config/experiments/predeployment.kgw.qwen3_32b.json \
  --output results/predeployment/kgw_qwen3_32b/state_00.json
```

For each iteration, run `propose`, reference validation, then `review`:

```bash
sbatch scripts/run_predeployment_agent_step.sbatch \
  propose results/predeployment/kgw_qwen3_32b/state_00.json \
  results/predeployment/kgw_qwen3_32b/state_01_proposed.json

sbatch scripts/run_reference_validation.sbatch \
  config/constitution.v1.yaml \
  config/experiments/reference_validation.kgw.qwen3_32b.json \
  results/predeployment/kgw_qwen3_32b/state_01_proposed.json \
  results/predeployment/kgw_qwen3_32b/iteration_01

sbatch scripts/run_predeployment_agent_step.sbatch \
  review results/predeployment/kgw_qwen3_32b/state_01_proposed.json \
  results/predeployment/kgw_qwen3_32b/state_01_reviewed.json \
  results/predeployment/kgw_qwen3_32b/iteration_01/screening_summary.json
```

Use each reviewed state as the next proposal input while its status is
`READY_FOR_PROPOSAL`. When it becomes `READY_TO_FINALIZE`:

```bash
python scripts/predeployment_workflow.py finalize \
  --state results/predeployment/kgw_qwen3_32b/state_08_reviewed.json \
  --output results/predeployment/kgw_qwen3_32b/policy.json

python scripts/predeployment_workflow.py test-plan \
  --policy results/predeployment/kgw_qwen3_32b/policy.json \
  --output results/predeployment/kgw_qwen3_32b/test_plan.json
```
