0. 
# 가상환경 'pathology' 생성
conda create -y -n pathology python=3.11

# 가상환경 활성화
conda activate pathology

# pip 업그레이드
pip install --upgrade pip

# 1. PyTorch 설치 (CUDA 12.2 호환을 위해 cu121 버전 지정)
# torch==2.2.2는 setup_quantum_env.sh의 요구사항입니다.
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# 2. Qiskit 및 양자 컴퓨팅 관련 라이브러리 설치 (버전 고정)
# Numpy 2.0 호환성 이슈 방지를 위해 numpy<2 설정이 중요합니다.
pip install "numpy<2" \
  qiskit==0.45.1 \
  qiskit-aer==0.13.3 \
  qiskit-machine-learning==0.6.1 \
  qiskit-algorithms==0.3.0

# 3. 데이터 처리 및 유틸리티 라이브러리 설치
pip install pandas tqdm scikit-learn

1. 
cd /home/junyeollee/QSANN/codes/bahn
python3 patient_labels/split_labels.py \
  --label PR \
  --labels-csv patient_labels/ERPRHER2.csv \
  --local-dir data/features_UNI_local \
  --global-dir data/features_UNI_global \
  --output-dir patient_labels/processed_labels


2. 
python3 src/pretrain_dual_adapters.py   --labels-csv patient_labels/processed_labels/PR_split_20251215_135619.csv   --quantum-script Quantum_path_v4.6.py   --output-dir outputs/v4_6_checkpoints   --device cuda:1  --early-stop


3. 
python3 src/cache_pairs_v4.6.py \
  --labels-csv patient_labels/processed_labels/PR_split_20251215_135619.csv \
  --adapter-path outputs/v4_6_checkpoints/adapter_dual_pretrained.pt \
  --quantum-script Quantum_path_v4.6.py \
  --cache-dir data/cache_v4_6_pairs \
  --device cuda:1  # 또는 cpu

4.
python3 quantum_runner_v4_6.py \
  --labels-csv patient_labels/processed_labels/PR_split_20251215_135619.csv \
  --cache-dir data/cache_v4_6_pairs \
  --quantum-script Quantum_path_v4.6.py \
  --output-root outputs/v4_6_runs \
  --device cuda:1 \
  --backend aer \
  --use-spsa \
  --max-parallel-threads 0
