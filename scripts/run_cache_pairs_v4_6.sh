#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_NAME="${ENV_NAME:-quantum_path}"
LABELS_CSV="${LABELS_CSV:-/Users/brianahn/VSCode/quantum_test/patient_labels/processed_labels/PR_split_20251211_222414.csv}"
ADAPTER_PATH="${ADAPTER_PATH:-${ROOT_DIR}/outputs/v4_6_checkpoints/adapter_dual_pretrained.pt}"
CACHE_DIR="${CACHE_DIR:-${ROOT_DIR}/dataset/cache_v4_6_pairs}"
QUANTUM_SCRIPT="${QUANTUM_SCRIPT:-${ROOT_DIR}/Quantum_path_v4.6.py}"
DEVICE="${DEVICE:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-0}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

if [[ -z "${LABELS_CSV}" || ! -f "${LABELS_CSV}" ]]; then
  echo "Could not find labels CSV. Set LABELS_CSV explicitly." >&2
  exit 1
fi

if [[ ! -f "${ADAPTER_PATH}" ]]; then
  echo "Adapter checkpoint not found at ${ADAPTER_PATH}. Set ADAPTER_PATH." >&2
  exit 1
fi

python "${ROOT_DIR}/src/cache_pairs_v4.6.py" \
  --labels-csv "${LABELS_CSV}" \
  --adapter-path "${ADAPTER_PATH}" \
  --cache-dir "${CACHE_DIR}" \
  --quantum-script "${QUANTUM_SCRIPT}" \
  --device "${DEVICE}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  "$@"
