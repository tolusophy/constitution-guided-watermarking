#!/bin/bash
#SBATCH --job-name=kgw_compact
#SBATCH --gres=gpu:2
#SBATCH --time=72:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=384G

set -euo pipefail
cd "${ARW_CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-arw}"
if [[ "${1:-}" != "compare" ]]; then
  python -u scripts/check_gpu_headroom.py \
    --minimum-free-gib "${ARW_MIN_FREE_GPU_GIB:-80}" \
    --timeout-seconds "${ARW_GPU_WAIT_SECONDS:-3600}"
fi
if [[ -n "${OPENAI_ENV_FILE:-}" ]]; then
  set -a; source "${OPENAI_ENV_FILE}"; set +a
fi
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
python scripts/run_compact_kgw.py "$@"
