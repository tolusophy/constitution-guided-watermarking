#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
# One experiment job on one GPU (or a slice of one). Pass your account and GPU request to sbatch, e.g.
#   sbatch -A <account> --gres=gpu:1 scripts/run_suite_job.sbatch rebuttal_suite.py test --policy hand --chunk 0/4
#   sbatch -A <account> --gres=gpu:1 scripts/run_suite_job.sbatch sweep_1b.py run --algorithm KGW --part 0/5
# Optional variables: ARW_CODE_DIR, CONDA_ENV (default arw), OPENAI_ENV_FILE, HF_HOME, MIN_FREE_GIB (default 45),
# REBUTTAL_SUITE (rebuttal_1b_20261109 for the camera-ready experiments).
set -euo pipefail
cd "${ARW_CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-arw}"
if [[ -n "${OPENAI_ENV_FILE:-}" ]]; then
  set -a; source "${OPENAI_ENV_FILE}"; set +a
fi
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Wait for free GPU memory; requeue (up to 48 times) when a shared card stays busy.
if ! python -u scripts/check_gpu_headroom.py --minimum-free-gib "${MIN_FREE_GIB:-45}" --expected-gpus 1 --timeout-seconds 600; then
  if [[ "${SLURM_RESTART_COUNT:-0}" -lt 48 ]]; then
    echo "{\"status\": \"REQUEUE_FOR_GPU_HEADROOM\", \"restart_count\": ${SLURM_RESTART_COUNT:-0}}"
    scontrol requeue "$SLURM_JOB_ID"; sleep 600
  fi
  exit 1
fi
script=$1; shift
python -u "scripts/$script" "$@"
