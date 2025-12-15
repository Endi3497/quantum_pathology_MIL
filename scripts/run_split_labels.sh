#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_NAME="${ENV_NAME:-quantum_path}"
LABEL="${LABEL:-PR}"  # ER | PR | HER2
RAW_LABELS="${RAW_LABELS:-${ROOT_DIR}/patient_labels/ERPRHER2.csv}"
LOCAL_DIR="${LOCAL_DIR:-${ROOT_DIR}/dataset/uni_2scale_TCGA-BRCA/features_UNI_local}"
GLOBAL_DIR="${GLOBAL_DIR:-${ROOT_DIR}/dataset/uni_2scale_TCGA-BRCA/features_UNI_global}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/patient_labels/processed_labels}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Please install Miniconda/Anaconda first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

mkdir -p "${OUTPUT_DIR}"

python "${ROOT_DIR}/patient_labels/split_labels.py" \
  --label "${LABEL}" \
  --labels-csv "${RAW_LABELS}" \
  --local-dir "${LOCAL_DIR}" \
  --global-dir "${GLOBAL_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
