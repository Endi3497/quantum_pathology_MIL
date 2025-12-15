#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_NAME="${ENV_NAME:-quantum_path}"
LABELS_CSV="${LABELS_CSV:-/Users/brianahn/VSCode/quantum_test/patient_labels/processed_labels/PR_split_20251211_222414.csv}"
CACHE_DIR="${CACHE_DIR:-${ROOT_DIR}/dataset/cache_v4_6_pairs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/v4_6_checkpoints}"
QUANTUM_SCRIPT="${QUANTUM_SCRIPT:-${ROOT_DIR}/Quantum_path_v4.6.py}"
DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-0.02}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PATIENCE="${PATIENCE:-15}"
MIN_DELTA="${MIN_DELTA:-0.0}"
BACKEND="${BACKEND:-aer}"  # aer | base
USE_SPSA="${USE_SPSA:-true}"
MAX_PARALLEL_THREADS="${MAX_PARALLEL_THREADS:-0}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

if [[ -z "${LABELS_CSV}" || ! -f "${LABELS_CSV}" ]]; then
  echo "Could not find labels CSV. Set LABELS_CSV explicitly." >&2
  exit 1
fi

if [[ ! -d "${CACHE_DIR}" ]]; then
  echo "Cache dir not found at ${CACHE_DIR}. Run cache step first or set CACHE_DIR." >&2
  exit 1
fi

EXTRA=()
if [[ "${USE_SPSA}" == "true" ]]; then
  EXTRA+=(--use-spsa)
fi

python "${ROOT_DIR}/quantum_runner_v4_6.py" \
  --labels-csv "${LABELS_CSV}" \
  --quantum-script "${QUANTUM_SCRIPT}" \
  --cache-dir "${CACHE_DIR}" \
  --output-root "${OUTPUT_ROOT}" \
  --device "${DEVICE}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --num-workers "${NUM_WORKERS}" \
  --patience "${PATIENCE}" \
  --min-delta "${MIN_DELTA}" \
  --backend "${BACKEND}" \
  --max-parallel-threads "${MAX_PARALLEL_THREADS}" \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
