0. cd /home/junyeollee/QSANN/codes/bahn

1. 
cd /home/junyeollee/QSANN/codes/bahn
python3 patient_labels/split_labels.py \
  --label PR \
  --labels-csv patient_labels/ERPRHER2.csv \
  --local-dir data/features_UNI_local \
  --global-dir data/features_UNI_global \
  --output-dir patient_labels/processed_labels


2. 
python3 src/pretrain_dual_adapters.py   --labels-csv patient_labels/processed_labels/PR_split_20251214_194855.csv   --quantum-script Quantum_path_v4.6.py   --output-dir outputs/v4_6_checkpoints   --device cuda  --early-stop

3.
python3 src/cache_pairs_v4.6.py \
  --labels-csv patient_labels/processed_labels/PR_split_*.csv \
  --adapter-path outputs/v4_6_checkpoints/adapter_dual_pretrained.pt \
  --quantum-script Quantum_path_v4.6.py \
  --cache-dir data/cache_v4_6_pairs \
  --device cuda   # 또는 cpu


4. 
python3 src/cache_pairs_v4.6.py \
  --labels-csv patient_labels/processed_labels/PR_split_20251214_194855.csv \
  --adapter-path outputs/v4_6_checkpoints/adapter_dual_pretrained.pt \
  --quantum-script Quantum_path_v4.6.py \
  --cache-dir data/cache_v4_6_pairs \
  --device cuda   # 또는 cpu
