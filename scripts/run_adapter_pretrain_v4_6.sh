#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_NAME="${ENV_NAME:-quantum_path}"
LABELS_CSV="${LABELS_CSV:-/Users/brianahn/VSCode/quantum_test/patient_labels/processed_labels/PR_split_20251211_222414.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/v4_6_checkpoints}"
QUANTUM_SCRIPT="${QUANTUM_SCRIPT:-${ROOT_DIR}/Quantum_path_v4.6.py}"
DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-1e-3}"
NUM_WORKERS="${NUM_WORKERS:-0}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

if [[ -z "${LABELS_CSV}" || ! -f "${LABELS_CSV}" ]]; then
  echo "Could not find labels CSV. Set LABELS_CSV explicitly." >&2
  exit 1
fi

python "${ROOT_DIR}/src/pretrain_dual_adapters.py" \
  --labels-csv "${LABELS_CSV}" \
  --output-dir "${OUTPUT_DIR}" \
  --quantum-script "${QUANTUM_SCRIPT}" \
  --device "${DEVICE}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --num-workers "${NUM_WORKERS}" \
  "$@"
