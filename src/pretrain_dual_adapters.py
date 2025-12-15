#!/usr/bin/env python3
"""
Pretrain dual adapters (local/global) jointly with a simple classifier, save weights.
Explicitly splits (B,32,1024) into local/global halves before the respective adapters.
Saves to outputs/v4_6_checkpoints/adapter_dual_pretrained.pt.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import importlib.util
import random
from sklearn.metrics import roc_auc_score


def load_model_class(script_path: Path):
    spec = importlib.util.spec_from_file_location("quantum_path_v46", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module.QuantumWSIModel_V4_6


class RawUNIDataset(Dataset):
    def __init__(self, rows, device: torch.device):
        self.rows = rows
        self.device = device

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        local = np.load(row["local_path"], allow_pickle=True)
        global_ = np.load(row["global_path"], allow_pickle=True)
        if not np.array_equal(local["patch_ids"], global_["patch_ids"]):
            raise ValueError(f"Patch IDs mismatch for {row['slide_id']}")
        feats = np.concatenate([local["features"], global_["features"]], axis=0)  # (32,1024)
        x = torch.tensor(feats, dtype=torch.float32, device=self.device)
        y = torch.tensor(row["label"], dtype=torch.long, device=self.device)
        return x, y


class DualAdapterPretrainer(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.adapter_local = base_model.adapter_local
        self.adapter_global = base_model.adapter_global
        self.classifier = nn.Linear(30, 2)
        self.internal_dim = 15

    def forward(self, x):
        B, P, D = x.shape
        num_pairs = P // 2
        local_raw = x[:, :num_pairs, :]
        global_raw = x[:, num_pairs:, :]

        flat_local = local_raw.reshape(B * num_pairs, D)
        flat_global = global_raw.reshape(B * num_pairs, D)

        local_feats = self.adapter_local(flat_local) * (np.pi / 2.0)
        global_feats = self.adapter_global(flat_global) * (np.pi / 2.0)

        local_feats = local_feats.reshape(B, num_pairs, self.internal_dim)
        global_feats = global_feats.reshape(B, num_pairs, self.internal_dim)
        pair_feats = torch.cat([local_feats, global_feats], dim=-1)  # (B,16,30)

        slide_feat = pair_feats.mean(dim=1)  # (B,30)
        logits = self.classifier(slide_feat)
        return logits


def parse_args():
    ap = argparse.ArgumentParser(description="Pretrain dual adapters and save weights.")
    ap.add_argument("--labels-csv", required=True, help="Processed labels CSV.")
    ap.add_argument("--output-dir", default="outputs/v4_6_checkpoints", help="Where to save adapter weights.")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda:1", "mps"])
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--quantum-script", default="Quantum_path_v4.6.py", help="Path to Quantum_path_v4.6.py")
    ap.add_argument("--early-stop", action="store_true", help="Enable early stopping on val loss.")
    ap.add_argument("--patience", type=int, default=20, help="Early stopping patience on val loss (0 = disable).")
    ap.add_argument("--min-delta", type=float, default=0.0, help="Minimum val loss improvement to reset patience.")
    return ap.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def filter_valid_rows(rows):
    """Keep only rows where local/global features have matching patch_ids and 16 patches."""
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
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    y_true_all, y_score_all = [], []
    torch.set_grad_enabled(is_train)
    progress = tqdm(loader, desc="train" if is_train else "eval", leave=False)
    for x, y in progress:
        if is_train:
            optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        if is_train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * y.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total += y.size(0)
        # collect for AUROC
        if logits.shape[1] == 2:
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            y_score_all.append(probs)
            y_true_all.append(y.detach().cpu().numpy())
        if total:
            progress.set_postfix(loss=total_loss / total, acc=total_correct / total)
    torch.set_grad_enabled(True)
    avg_loss = total_loss / max(total, 1)
    acc = total_correct / max(total, 1)
    auc = None
    if y_true_all and y_score_all:
        y_true_flat = np.concatenate(y_true_all)
        y_score_flat = np.concatenate(y_score_all)
        if len(np.unique(y_true_flat)) >= 2:
            auc = roc_auc_score(y_true_flat, y_score_flat)
    return {"loss": avg_loss, "acc": acc, "auc": auc, "n": total}


def main():
    args = parse_args()
    set_seed(42)
    device = select_device(args.device)
    labels_path = Path(args.labels_csv)
    df = pd.read_csv(labels_path)
    required = {"slide_id", "patient_id", "split", "label", "local_path", "global_path"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(f"Missing columns in labels CSV: {missing}")

    # use train/val only
    train_rows = filter_valid_rows(df[df["split"] == "train"].to_dict(orient="records"))
    val_rows = filter_valid_rows(df[df["split"] == "val"].to_dict(orient="records"))

    QuantumWSIModel_V4_6 = load_model_class(Path(args.quantum_script))
    base_model = QuantumWSIModel_V4_6()
    pre_model = DualAdapterPretrainer(base_model).to(device)

    train_loader = DataLoader(RawUNIDataset(train_rows, device), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(RawUNIDataset(val_rows, device), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(pre_model.parameters(), lr=args.lr)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = out_dir / "adapter_dual_pretrained.pt"
    log_path = out_dir / f"adapter_dual_pretrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_file = open(log_path, "a", buffering=1)

    def log(msg: str):
        print(msg)
        log_file.write(msg + "\n")

    best_val = float("inf")
    best_epoch = 0
    wait = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(pre_model, train_loader, criterion, optimizer)
        val_metrics = run_epoch(pre_model, val_loader, criterion, optimizer=None)
        def fmt_auc(v):
            return "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"
        log(f"[Epoch {epoch}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} train_auc={fmt_auc(train_metrics['auc'])} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} val_auc={fmt_auc(val_metrics['auc'])}")
        if val_metrics["loss"] < best_val - args.min_delta:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            wait = 0
            torch.save({
                "adapter_local": pre_model.adapter_local.state_dict(),
                "adapter_global": pre_model.adapter_global.state_dict(),
            }, adapter_path)
        else:
            wait += 1
            if args.early_stop and args.patience > 0 and wait >= args.patience:
                log(f"[EARLY STOP] No val improvement for {wait} epochs (best at epoch {best_epoch}).")
                break

    log(f"[OK] Dual adapter weights saved to {adapter_path}")
    if best_epoch:
        log(f"[OK] Best val_loss={best_val:.4f} at epoch {best_epoch}")
    log(f"[OK] Log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
