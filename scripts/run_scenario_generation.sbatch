#!/bin/bash
#SBATCH --job-name=constitution_data
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

cd "${ARW_CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-arw}"
mkdir -p logs

CONSTITUTION=${1:-config/constitution.v1.yaml}
COUNT=${2:-4}
OUTPUT_DIR=${3:-data/constitutions/v2}
GENERATION_BATCH_SIZE=${GENERATION_BATCH_SIZE:-10}
CRITIC_WORKERS=${CRITIC_WORKERS:-8}
VERIFIER_PORT=${VERIFIER_SERVER_PORT:-8000}
CRITIC_PORT=${CRITIC_SERVER_PORT:-8001}
mkdir -p "${OUTPUT_DIR}"

resolve_server_node() {
  local name=$1
  local job_id=$2
  local node
  local state
  for _ in $(seq 1 120); do
    node=$(squeue -h -j "${job_id}" -o "%N")
    if [[ -n "${node}" && "${node}" != "(null)" ]]; then
      printf '%s' "${node}"
      return 0
    fi
    state=$(sacct -n -X -j "${job_id}" --format=State | awk 'NF {print $1; exit}')
    case "${state}" in
      FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*)
        echo "${name} server job ${job_id} entered terminal state ${state}" >&2
        return 1
        ;;
    esac
    sleep 15
  done
  echo "Timed out waiting for ${name} server job ${job_id} to receive a node" >&2
  return 1
}

if [[ -z "${VERIFICATION_AGENT_BASE_URL:-}" && -n "${VERIFIER_SERVER_JOB_ID:-}" ]]; then
  VERIFIER_NODE=$(resolve_server_node verifier "${VERIFIER_SERVER_JOB_ID}")
  export VERIFICATION_AGENT_BASE_URL="http://${VERIFIER_NODE}:${VERIFIER_PORT}/v1"
fi
if [[ -z "${CRITIC_AGENT_BASE_URL:-}" && -n "${CRITIC_SERVER_JOB_ID:-}" ]]; then
  CRITIC_NODE=$(resolve_server_node critic "${CRITIC_SERVER_JOB_ID}")
  export CRITIC_AGENT_BASE_URL="http://${CRITIC_NODE}:${CRITIC_PORT}/v1"
fi

wait_for_api() {
  local name=$1
  local base_url=$2
  for _ in $(seq 1 120); do
    if curl -fsS "${base_url}/models" >/dev/null; then
      echo "${name} is ready at ${base_url}"
      return 0
    fi
    sleep 15
  done
  echo "Timed out waiting for ${name} at ${base_url}" >&2
  return 1
}

wait_for_api verifier "${VERIFICATION_AGENT_BASE_URL:?Verifier endpoint is required}"
wait_for_api critic "${CRITIC_AGENT_BASE_URL:?Critic endpoint is required}"

python scripts/preflight_experiment.py \
  --constitution "${CONSTITUTION}" \
  --stage scenario \
  --check-agent-endpoints

GENERATION_ARGS=(
  --constitution "${CONSTITUTION}"
  --output-dir "${OUTPUT_DIR}"
  --count-per-rule-stratum "${COUNT}"
  --generation-batch-size "${GENERATION_BATCH_SIZE}"
  --critic-workers "${CRITIC_WORKERS}"
  --resume
)
if [[ -n "${SCENARIO_STRATA:-}" ]]; then
  read -r -a STRATA <<< "${SCENARIO_STRATA}"
  GENERATION_ARGS+=(--strata "${STRATA[@]}")
fi
if [[ "${REFRESH_OVERLAP_PLAN:-0}" == "1" && ! -f "${OUTPUT_DIR}/progress.json" ]]; then
  GENERATION_ARGS+=(--refresh-overlap-plan)
fi
if [[ "${REQUIRE_REVIEWED_OVERLAP_PLAN:-0}" == "1" ]]; then
  GENERATION_ARGS+=(--require-reviewed-overlap-plan)
fi

python scripts/generate_constitution_dataset.py "${GENERATION_ARGS[@]}"
