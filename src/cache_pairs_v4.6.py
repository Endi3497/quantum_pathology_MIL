#!/usr/bin/env python3
"""
Cache 30D paired features (15 local + 15 global) using pretrained dual adapters.
Outputs .npz per slide in dataset/cache_v4_6_pairs/<slide_id>.npz with key 'pair_feats'.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import importlib.util


def load_model_class(script_path: Path):
    spec = importlib.util.spec_from_file_location("quantum_path_v46", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module.QuantumWSIModel_V4_6


class RawUNIDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        local = np.load(row["local_path"], allow_pickle=True)
        global_ = np.load(row["global_path"], allow_pickle=True)
        if not np.array_equal(local["patch_ids"], global_["patch_ids"]):
            raise ValueError(f"Patch IDs mismatch for {row['slide_id']}")
        feats = np.concatenate([local["features"], global_["features"]], axis=0)  # (32,1024)
        return feats.astype(np.float32), row["slide_id"]


def parse_args():
    ap = argparse.ArgumentParser(description="Cache paired 30D features with pretrained dual adapters.")
    ap.add_argument("--labels-csv", required=True, help="Processed labels CSV.")
    ap.add_argument("--adapter-path", required=True, help="Path to pretrained dual adapter weights (.pt).")
    ap.add_argument("--cache-dir", default="dataset/cache_v4_6_pairs", help="Where to save cached pairs.")
    ap.add_argument("--device", default="cuda:1", choices=["cpu", "cuda:1", "mps"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--quantum-script", default="Quantum_path_v4.6.py", help="Path to Quantum_path_v4.6.py")
    return ap.parse_args()


def filter_valid_rows(rows):
    valid = []
    dropped = 0
    dropped_ids = []
    for r in rows:
        try:
            local = np.load(r["local_path"], allow_pickle=True)
            global_ = np.load(r["global_path"], allow_pickle=True)
            lf = local["features"]
            gf = global_["features"]
            if lf.shape[0] != gf.shape[0]:
                dropped += 1
                dropped_ids.append((r["slide_id"], f"mismatch count {lf.shape[0]} vs {gf.shape[0]}"))
                continue
            if lf.shape[0] != 16:
                dropped += 1
                dropped_ids.append((r["slide_id"], f"patch count {lf.shape[0]}"))
                continue
            if not np.array_equal(local["patch_ids"], global_["patch_ids"]):
                dropped += 1
                dropped_ids.append((r["slide_id"], "patch_ids mismatch"))
                continue
        except Exception as e:
            dropped += 1
            dropped_ids.append((r.get("slide_id", "unknown"), f"exception {e}"))
            continue
        valid.append(r)
    print(f"[INFO] Filtered rows: kept {len(valid)}/{len(rows)} with 16 matching patches.")
    if dropped_ids:
        print("[INFO] Dropped slides (first 10 shown):")
        for sid, reason in dropped_ids[:10]:
            print(f"  - {sid}: {reason}")
    return valid


def select_device(name: str) -> torch.device:
    name = name.lower()
    if name == "cuda:1" and torch.cuda.is_available():
        return torch.device("cuda:1")
    if name == "mps" and torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")


def main():
    args = parse_args()
    device = select_device(args.device)
    labels_path = Path(args.labels_csv)
    df = pd.read_csv(labels_path)
    required = {"slide_id", "patient_id", "split", "label", "local_path", "global_path"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(f"Missing columns in labels CSV: {missing}")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    QuantumWSIModel_V4_6 = load_model_class(Path(args.quantum_script))
    model = QuantumWSIModel_V4_6(use_cached_pairs=False)
    state = torch.load(args.adapter_path, map_location="cpu")
    model.adapter_local.load_state_dict(state["adapter_local"])
    model.adapter_global.load_state_dict(state["adapter_global"])
    model.freeze_adapters()
    model.to(device)
    model.eval()

    valid_rows = filter_valid_rows(df.to_dict(orient="records"))

    loader = DataLoader(
        RawUNIDataset(valid_rows),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    with torch.no_grad():
        for batch_feats, slide_ids in tqdm(loader, desc="caching", leave=False):
            batch_feats = batch_feats.to(device)  # (B,32,1024)
            B, P, D = batch_feats.shape
            num_pairs = P // 2
            local_raw = batch_feats[:, :num_pairs, :]
            global_raw = batch_feats[:, num_pairs:, :]

            flat_local = local_raw.reshape(B * num_pairs, D)
            flat_global = global_raw.reshape(B * num_pairs, D)

            local_feats = model.adapter_local(flat_local) * (np.pi / 2.0)
            global_feats = model.adapter_global(flat_global) * (np.pi / 2.0)

            local_feats = local_feats.reshape(B, num_pairs, model.internal_dim)
            global_feats = global_feats.reshape(B, num_pairs, model.internal_dim)
            pair_feats = torch.cat([local_feats, global_feats], dim=-1)  # (B,16,30)
            pair_feats_np = pair_feats.cpu().numpy().astype(np.float32)
            for i in range(B):
                out_path = cache_dir / f"{slide_ids[i]}.npz"
                np.savez_compressed(out_path, pair_feats=pair_feats_np[i])

    print(f"[OK] Cached pairs written to {cache_dir}")


if __name__ == "__main__":
    main()
