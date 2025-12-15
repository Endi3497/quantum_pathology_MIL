#!/usr/bin/env python3
"""
V4.6 runner with cached pairs (dual-stream adapters), optional SPSA, and Aer parallel threads.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import WeightedRandomSampler
from tqdm import tqdm


def load_model_class(script_path: Path):
    spec = importlib.util.spec_from_file_location("quantum_path_v46", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module.QuantumWSIModel_V4_6


class CachedPairDataset(Dataset):
    def __init__(self, rows: List[dict], cache_dir: Path, device: torch.device):
        self.rows = rows
        self.cache_dir = cache_dir
        self.device = device

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        slide_id = row["slide_id"]
        cache_path = self.cache_dir / f"{slide_id}.npz"
        data = np.load(cache_path, allow_pickle=True)
        pair_feats = data["pair_feats"]  # (16, 30)
        x = torch.tensor(pair_feats, dtype=torch.float32, device=self.device)
        y = torch.tensor(row["label"], dtype=torch.long, device=self.device)
        return x, y

def make_loaders(df, cache_dir: Path, device: torch.device, batch_size: int, num_workers: int):
    loaders = {}
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split]
        rows = split_df.to_dict(orient="records")
        ds = CachedPairDataset(rows, cache_dir, device)
        
        sampler = None
        shuffle = (split == "train")
        
        # --- FIX: Balanced Sampling for Train ---
        if split == "train":
            # 1. Calculate weight for each class
            labels = split_df["label"].values
            class_counts = np.bincount(labels)
            # Handle potential division by zero if a class is missing
            class_weights = 1.0 / np.maximum(class_counts, 1)
            
            # 2. Assign weight to each sample
            sample_weights = class_weights[labels]
            
            # 3. Create Sampler
            sampler = WeightedRandomSampler(
                weights=torch.from_numpy(sample_weights).double(),
                num_samples=len(sample_weights),
                replacement=True
            )
            shuffle = False # Sampler and Shuffle are mutually exclusive
        # ----------------------------------------

        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler, # Pass the sampler here
            num_workers=num_workers,
            pin_memory=False,
        )
    return loaders


def filter_cached_rows(df, cache_dir: Path):
    """Keep only rows with existing cached npz files; log dropped ones."""
    keep = []
    dropped = []
    for _, row in df.iterrows():
        cache_path = cache_dir / f"{row['slide_id']}.npz"
        if cache_path.exists():
            keep.append(row)
        else:
            dropped.append((row["slide_id"], str(cache_path)))
    if dropped:
        print(f"[WARN] Dropping {len(dropped)} slides missing cache files. First 5:")
        for sid, path in dropped[:5]:
            print(f"  - {sid} (missing {path})")
    return pd.DataFrame(keep)


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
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
        if total:
            progress.set_postfix(loss=total_loss / total, acc=total_correct / total)
    torch.set_grad_enabled(True)
    avg_loss = total_loss / max(total, 1)
    acc = total_correct / max(total, 1)
    return {"loss": avg_loss, "acc": acc, "n": total}


def select_device(name: str) -> torch.device:
    name = name.lower()
    if name == "cuda:1" and torch.cuda.is_available():
        return torch.device("cuda:1")
    if name == "mps" and torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train QuantumWSIModel_V4_6 on cached pair features.")
    parser.add_argument("--labels-csv", required=True, help="Processed labels CSV with splits.")
    parser.add_argument("--quantum-script", default="Quantum_path_v4.6.py", help="Path to Quantum_path_v4.6.py.")
    parser.add_argument("--cache-dir", default="dataset/cache_v4_6_pairs", help="Directory with cached pair npz files.")
    parser.add_argument("--output-root", default="outputs/v4_6_checkpoints", help="Root directory for run artifacts.")
    parser.add_argument("--device", default="cuda:1", choices=["cpu", "cuda:1", "mps"], help="Compute device (default cpu).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience on val loss.")
    parser.add_argument("--min-delta", type=float, default=0.0, help="Minimum improvement to reset patience.")
    parser.add_argument("--backend", choices=["base", "aer"], default="aer", help="Backend for QNNs.")
    parser.add_argument("--use-spsa", action="store_true", help="Use SPSA gradient for QNNs.")
    parser.add_argument("--max-parallel-threads", type=int, default=0, help="Aer max_parallel_threads (0=auto).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    labels_path = Path(args.labels_csv)
    label_tag = labels_path.stem
    run_dir = Path(args.output_root) / f"run_{label_tag}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "train.log"
    log_file = open(log_path, "a", buffering=1)

    def log(msg: str) -> None:
        print(msg)
        log_file.write(msg + "\n")

    log(f"[INFO] Using device: {device}")

    df = pd.read_csv(labels_path)
    required_cols = {"slide_id", "patient_id", "split", "label"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Missing columns in labels CSV: {missing}")

    cache_dir = Path(args.cache_dir)
    if not cache_dir.exists():
        raise FileNotFoundError(f"Cache dir not found: {cache_dir}")

    df = filter_cached_rows(df, cache_dir)

    QuantumWSIModel_V4_6 = load_model_class(Path(args.quantum_script))
    model = QuantumWSIModel_V4_6(
        backend_type=args.backend,
        use_spsa=args.use_spsa,
        max_parallel_threads=args.max_parallel_threads,
        use_cached_pairs=True,
    ).to(device)

    # loaders = make_loaders(df, cache_dir, device, args.batch_size, args.num_workers)
    # class_weights = torch.tensor([1.0, 5.0], device=device)
    # criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    # optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    loaders = make_loaders(df, cache_dir, device, args.batch_size, args.num_workers)
    # FIX: Use standard Loss because the Sampler already balances the data 50/50
    criterion = torch.nn.CrossEntropyLoss() 
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ckpt_path = run_dir / "best.pt"
    metrics_path = run_dir / "metrics.json"

    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history = {"train": [], "val": []}

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer)
        val_metrics = run_epoch(model, loaders["val"], criterion, optimizer=None)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        log(
            f"[Epoch {epoch}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}"
        )
        if val_metrics["loss"] < best_val - args.min_delta:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            wait = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": best_val}, ckpt_path)
        else:
            wait += 1

        if wait >= args.patience:
            log(f"[EARLY STOP] No val improvement for {wait} epochs (best at epoch {best_epoch}).")
            break

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state"])
        log(f"[INFO] Loaded best checkpoint from epoch {state['epoch']} (val_loss={state['val_loss']:.4f})")

    test_metrics = run_epoch(model, loaders["test"], criterion, optimizer=None)
    log(f"[TEST] loss={test_metrics['loss']:.4f} acc={test_metrics['acc']:.4f}")

    metrics = {
        "train": history["train"],
        "val": history["val"],
        "test": test_metrics,
        "best_val_loss": best_val,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"[OK] Metrics saved to {metrics_path}")
    if ckpt_path.exists():
        log(f"[OK] Best checkpoint saved to {ckpt_path}")
    log(f"[OK] Log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
