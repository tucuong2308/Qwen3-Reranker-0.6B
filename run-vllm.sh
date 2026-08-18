#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CONDA_ENV="${CONDA_ENV:-llm}"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-reranker-0.6b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
DTYPE="${DTYPE:-auto}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
TEMPLATE_FILE="${TEMPLATE_FILE:-${SCRIPT_DIR}/qwen3_reranker.jinja}"

HF_OVERRIDES='{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}'

if ! command -v conda >/dev/null 2>&1; then
  for conda_script in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh" \
    "/opt/conda/etc/profile.d/conda.sh"; do
    if [[ -f "${conda_script}" ]]; then
      # shellcheck disable=SC1090
      source "${conda_script}"
      break
    fi
  done
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda was not found. Install Miniconda/Anaconda first." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "Error: vLLM is not installed in Conda environment '${CONDA_ENV}'." >&2
  echo "Run: conda activate ${CONDA_ENV} && python -m pip install -U vllm" >&2
  exit 1
fi

if [[ ! -s "${MODEL_DIR}/model.safetensors" ]]; then
  echo "Error: model.safetensors was not found in ${MODEL_DIR}." >&2
  echo "If this is a Git clone, run: git lfs pull" >&2
  exit 1
fi

if [[ ! -f "${TEMPLATE_FILE}" ]]; then
  echo "Error: reranker template was not found: ${TEMPLATE_FILE}" >&2
  exit 1
fi

echo "Starting ${SERVED_MODEL_NAME} from ${MODEL_DIR}"
echo "Rerank endpoint: http://${HOST}:${PORT}/v1/rerank"
echo "Score endpoint : http://${HOST}:${PORT}/score"

exec vllm serve "${MODEL_DIR}" \
  --runner pooling \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --hf-overrides "${HF_OVERRIDES}" \
  --chat-template "${TEMPLATE_FILE}" \
  --dtype "${DTYPE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --enable-prefix-caching \
  --host "${HOST}" \
  --port "${PORT}" \
  "$@"
