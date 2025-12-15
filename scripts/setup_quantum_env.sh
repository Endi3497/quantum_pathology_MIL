#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="quantum_path"
PY_VER="3.11"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Please install Miniconda/Anaconda first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[ERROR] Conda env '${ENV_NAME}' already exists and may be contaminated."
  echo "Remove it first with: conda env remove -n ${ENV_NAME}"
  exit 1
fi

echo "[INFO] Creating conda env '${ENV_NAME}' (python ${PY_VER})..."
conda create -y -n "${ENV_NAME}" python="${PY_VER}"

conda activate "${ENV_NAME}"

echo "[INFO] Installing python packages (CPU)..."
pip install --upgrade pip
pip install \
  "numpy<2" \
  torch==2.2.2 \
  qiskit==0.45.1 \
  qiskit-aer==0.13.3 \
  qiskit-machine-learning==0.6.1 \
  qiskit-algorithms==0.3.0 \
  pandas \
  tqdm \
  scikit-learn

python - <<'PY'
import torch, qiskit, qiskit_aer, qiskit_machine_learning, numpy
try:
    from qiskit_algorithms.gradients import SPSAEstimatorGradient
    src = "qiskit_algorithms.gradients"
except Exception:
    from qiskit_machine_learning.gradients import SPSAEstimatorGradient  # type: ignore
    src = "qiskit_machine_learning.gradients"
print("torch", torch.__version__)
print("qiskit", qiskit.__version__)
print("qiskit-aer", qiskit_aer.__version__)
print("qiskit-machine-learning", qiskit_machine_learning.__version__)
print(f"SPSAEstimatorGradient OK from {src}:", SPSAEstimatorGradient)
PY

echo "[OK] Environment '${ENV_NAME}' is ready."
