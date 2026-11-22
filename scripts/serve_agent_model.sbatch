#!/bin/bash
#SBATCH --job-name=wm_agent_server
#SBATCH --gres=gpu:4
#SBATCH --time=48:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G

set -euo pipefail

export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
# FlashInfer's sampler cannot initialize on older RTX 6000 nodes. The
# PyTorch sampler is architecture-independent and preserves sampling semantics.
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

cd "${ARW_CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${AGENT_ENV:-vllm}"
mkdir -p logs

MODEL=${1:?Usage: sbatch serve_agent_model.sbatch MODEL PORT TENSOR_PARALLEL_SIZE [MAX_MODEL_LEN] [REASONING_PARSER]}
PORT=${2:-8000}
TP=${3:-4}
MAX_MODEL_LEN=${4:-16384}
REASONING_PARSER=${5:-}
GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.90}
MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-4}

ARGS=(
  --model "${MODEL}"
  --host 0.0.0.0
  --port "${PORT}"
  --tensor-parallel-size "${TP}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --trust-remote-code
)
if [[ -n "${REASONING_PARSER}" ]]; then
  ARGS+=(--reasoning-parser "${REASONING_PARSER}")
fi

echo "Serving ${MODEL} on $(hostname):${PORT} with TP=${TP} max_model_len=${MAX_MODEL_LEN} gpu_memory_utilization=${GPU_MEMORY_UTILIZATION} max_num_seqs=${MAX_NUM_SEQS} flashinfer_sampler=${VLLM_USE_FLASHINFER_SAMPLER}"

python -m vllm.entrypoints.openai.api_server "${ARGS[@]}"
