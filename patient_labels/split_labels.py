#!/usr/bin/env python3
"""
Patient-level splitter for TCGA-BRCA UNI features.

Rules:
- Keep only DX1 slides.
- Keep only Positive/Negative for the chosen biomarker (ER/PR/HER2).
- Drop slides missing either local or global UNI NPZ.
- Patient-level split: 15% test, then 15% of remaining for val (~17.65% of train+val),
  seed=42 for reproducibility.
- Output one CSV per label to patient_labels/processed_labels.

Columns:
    slide_id   (basename without .svs)
    patient_id (first 12 chars of TCGA ID)
    split      (train/val/test)
    label      (1 for Positive, 0 for Negative)
    local_path (absolute path to local NPZ)
    global_path(absolute path to global NPZ)
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import List
import numpy as np

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


LABEL_COLUMNS = {
    "ER": "ER_status_BCR",
    "PR": "PR_status_BCR",
    "HER2": "HER2_status_BCR",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate per-label patient splits.")
    parser.add_argument(
        "--label",
        choices=["ER", "PR", "HER2"],
        required=True,
        help="Biomarker to process.",
    )
    parser.add_argument(
        "--labels-csv",
        default="patient_labels/ERPRHER2.csv",
        help="Path to raw labels CSV (with ER/PR/HER2 columns).",
    )
    parser.add_argument(
        "--local-dir",
        default="dataset/uni_2scale_TCGA-BRCA/features_UNI_local",
        help="Directory with local UNI NPZ files.",
    )
    parser.add_argument(
        "--global-dir",
        default="dataset/uni_2scale_TCGA-BRCA/features_UNI_global",
        help="Directory with global UNI NPZ files.",
    )
    parser.add_argument(
        "--output-dir",
        default="patient_labels/processed_labels",
        help="Where to write processed CSVs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for patient splits.",
    )
    return parser.parse_args()


def load_labels(path: str, label_key: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    col = LABEL_COLUMNS[label_key]

    # Normalize column names
    df = df.rename(columns={"File Name": "file_name"})

    # Strip .svs extension to match NPZ basenames
    df["slide_id"] = df["file_name"].str.replace(".svs", "", regex=False)

    # DX filter
    df = df[df["slide_id"].str.contains("-DX1")]

    # Keep only Positive/Negative
    df = df[df[col].isin(["Positive", "Negative"])]

    # Encode label
    df["label"] = df[col].map({"Positive": 1, "Negative": 0})

    # Patient ID = first 12 chars (TCGA case)
    df["patient_id"] = df["slide_id"].str.slice(0, 12)

    return df[["slide_id", "patient_id", "label"]]


def ensure_feature_pairs(df: pd.DataFrame, local_dir: Path, global_dir: Path) -> pd.DataFrame:
    local_set = {p.stem for p in local_dir.glob("*.npz")}
    global_set = {p.stem for p in global_dir.glob("*.npz")}
    both = local_set & global_set
    before = len(df)
    df = df[df["slide_id"].isin(both)].copy()
    removed = before - len(df)
    if removed:
        print(f"[INFO] Removed {removed} slides missing paired features.")
    df["local_path"] = df["slide_id"].apply(lambda x: str(local_dir / f"{x}.npz"))
    df["global_path"] = df["slide_id"].apply(lambda x: str(global_dir / f"{x}.npz"))
    return df


def check_patient_label_consistency(df: pd.DataFrame) -> pd.DataFrame:
    patient_to_labels = defaultdict(set)
    for _, row in df.iterrows():
        patient_to_labels[row["patient_id"]].add(row["label"])
    inconsistent = [p for p, labs in patient_to_labels.items() if len(labs) > 1]
    if inconsistent:
        print(f"[WARN] Dropping {len(inconsistent)} patients with inconsistent labels: {inconsistent}")
        df = df[~df["patient_id"].isin(inconsistent)].copy()
    return df


def stratified_patient_split(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Stratified patient-level split:
      - 15% patients -> test
      - 15% of remaining patients -> val (i.e., ~17.65% of train+val)
    """
    patient_labels = (
        df[["patient_id", "label"]]
        .drop_duplicates()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    patients = patient_labels["patient_id"].to_numpy()
    labels = patient_labels["label"].to_numpy()

    if len(np.unique(labels)) < 2:
        raise ValueError("Need at least two classes for stratified split.")

    test_size = 0.15
    val_size_remaining = 0.15 / 0.85  # ~0.1765 of train+val

    sss_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    train_val_idx, test_idx = next(sss_test.split(patients.reshape(-1, 1), labels))

    patients_train_val = patients[train_val_idx]
    labels_train_val = labels[train_val_idx]

    sss_val = StratifiedShuffleSplit(
        n_splits=1, test_size=val_size_remaining, random_state=seed
    )
    train_idx, val_idx = next(
        sss_val.split(patients_train_val.reshape(-1, 1), labels_train_val)
    )

    test_patients = set(patients[test_idx])
    val_patients = set(patients_train_val[val_idx])
    train_patients = set(patients_train_val[train_idx])

    def assign_split(pid: str) -> str:
        if pid in test_patients:
            return "test"
        if pid in val_patients:
            return "val"
        return "train"

    df["split"] = df["patient_id"].apply(assign_split)
    return df


def summarize(df: pd.DataFrame) -> None:
    print("\n[SUMMARY] Counts by split and label:")
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(counts)
    print("\n[SUMMARY] Patients per split:")
    patients = df.groupby("split")["patient_id"].nunique()
    print(patients)


def main() -> None:
    args = parse_args()
    label_key = args.label
    local_dir = Path(args.local_dir).resolve()
    global_dir = Path(args.global_dir).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_labels(args.labels_csv, label_key)
    df = ensure_feature_pairs(df, local_dir, global_dir)
    df = check_patient_label_consistency(df)
    df = stratified_patient_split(df, args.seed)

    # Reorder columns
    df = df[["slide_id", "patient_id", "split", "label", "local_path", "global_path"]]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"{label_key}_split_{timestamp}.csv"
    df.to_csv(out_path, index=False)
    summarize(df)
    print(f"\n[OK] Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
