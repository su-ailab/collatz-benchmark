#!/usr/bin/env python3
"""
Prefix length ablation.
Train transformer at L=5,10,40 and evaluate on random+bitlength splits.
L=20 already done (best_model.pt).
"""

import json
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import f1_score, balanced_accuracy_score

from tokenizer import tokenize_batch_from_df
from transformer_model import CollatzTransformer

RESULTS_DIR = Path("results/transformer")
CHECKPOINT_DIR = Path("checkpoints/transformer")

TARGETS = {
    'stopping_time_residual_decile': 10,
    'max_altitude_log2_residual_decile': 10,
    'family_guarded': 101,
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42


class CollatzPrefixDataset(Dataset):
    def __init__(self, tokens, masks, labels):
        self.tokens = torch.from_numpy(tokens)
        self.masks = torch.from_numpy(masks)
        self.labels = {k: torch.from_numpy(v) for k, v in labels.items()}

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        item = {'tokens': self.tokens[idx], 'mask': self.masks[idx]}
        for k, v in self.labels.items():
            item[k] = v[idx]
        return item


def load_data(prefix_length, max_train=500_000, max_val=50_000):
    """Load and tokenize data for a given prefix length."""
    features_df = pd.read_parquet("data/features_final.parquet")

    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']
    family_mapped = np.array([label_map.get(int(v), OTHER_ID)
                              for v in features_df['family_guarded'].values], dtype=np.int64)

    splits = np.load("data/splits/random.npz")
    train_idx = splits['train']
    val_idx = splits['val']

    rng = np.random.RandomState(SEED)
    if len(train_idx) > max_train:
        train_idx = train_idx[rng.choice(len(train_idx), max_train, replace=False)]
    if len(val_idx) > max_val:
        val_idx = val_idx[rng.choice(len(val_idx), max_val, replace=False)]

    def tokenize_indices(indices):
        chunk_size = 100_000
        chunk_ids = np.unique(indices // chunk_size)
        all_t, all_m, all_o = [], [], []
        for cid in chunk_ids:
            mask = (indices // chunk_size) == cid
            local = indices[mask] % chunk_size
            df = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
            t, m = tokenize_batch_from_df(df.iloc[local], prefix_length)
            all_t.append(t); all_m.append(m); all_o.append(indices[mask])
            del df
        return np.concatenate(all_t), np.concatenate(all_m), np.concatenate(all_o)

    train_tok, train_mask, train_order = tokenize_indices(train_idx)
    val_tok, val_mask, val_order = tokenize_indices(val_idx)

    def get_labels(order):
        return {
            'stopping_time_residual_decile': features_df.iloc[order]['stopping_time_residual_decile'].values.astype(np.int64),
            'max_altitude_log2_residual_decile': features_df.iloc[order]['max_altitude_log2_residual_decile'].values.astype(np.int64),
            'family_guarded': family_mapped[order],
        }

    train_ds = CollatzPrefixDataset(train_tok, train_mask, get_labels(train_order))
    val_ds = CollatzPrefixDataset(val_tok, val_mask, get_labels(val_order))
    return train_ds, val_ds


def train_model(prefix_length, epochs=20):
    """Train transformer for a specific prefix length."""
    print(f"\n{'='*60}")
    print(f"Prefix Length = {prefix_length}")
    print(f"{'='*60}", flush=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_ds, val_ds = load_data(prefix_length, max_train=500_000, max_val=50_000)
    print(f"  Train: {len(train_ds):,}, Val: {len(val_ds):,}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False,
                            num_workers=2, pin_memory=True)

    model = CollatzTransformer(
        input_dim=5, d_model=128, nhead=4, num_layers=4,
        num_classes=TARGETS, dropout=0.1, max_len=prefix_length+4,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    total_steps = len(train_loader) * epochs
    warmup = 200

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    target_weights = {
        'stopping_time_residual_decile': 1.0,
        'max_altitude_log2_residual_decile': 1.0,
        'family_guarded': 2.0,
    }

    best_f1 = -1
    best_results = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        for batch in train_loader:
            tokens = batch['tokens'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            optimizer.zero_grad()
            logits = model(tokens, mask)
            loss = sum(target_weights[k] * F.cross_entropy(logits[k], batch[k].to(DEVICE))
                      for k in TARGETS)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1

        # Eval
        model.eval()
        all_preds = {k: [] for k in TARGETS}
        all_labels = {k: [] for k in TARGETS}
        with torch.no_grad():
            for batch in val_loader:
                tokens = batch['tokens'].to(DEVICE)
                mask = batch['mask'].to(DEVICE)
                logits = model(tokens, mask)
                for k in TARGETS:
                    all_preds[k].append(logits[k].argmax(-1).cpu().numpy())
                    all_labels[k].append(batch[k].numpy())

        val_results = {}
        for k in TARGETS:
            p = np.concatenate(all_preds[k])
            l = np.concatenate(all_labels[k])
            val_results[k] = round(float(f1_score(l, p, average='macro', zero_division=0)), 4)

        avg_f1 = np.mean(list(val_results.values()))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:2d}/{epochs} | loss={total_loss/n_batches:.4f} | "
                  f"ST={val_results['stopping_time_residual_decile']:.4f} "
                  f"MA={val_results['max_altitude_log2_residual_decile']:.4f} "
                  f"Fam={val_results['family_guarded']:.4f} | avg={avg_f1:.4f}", flush=True)

        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_results = val_results.copy()
            torch.save(model.state_dict(),
                      CHECKPOINT_DIR / f"ablation_L{prefix_length}_best.pt")

    print(f"  Best: ST={best_results['stopping_time_residual_decile']:.4f} "
          f"MA={best_results['max_altitude_log2_residual_decile']:.4f} "
          f"Fam={best_results['family_guarded']:.4f} | avg={best_f1:.4f}", flush=True)

    return best_results, best_f1


def main():
    print(f"Device: {DEVICE}", flush=True)

    # L=20 results from main training
    with open(RESULTS_DIR / "all_splits_results.json") as f:
        l20 = json.load(f)
    l20_val = {
        'stopping_time_residual_decile': l20['random']['stopping_time_residual_decile']['macro_f1'],
        'max_altitude_log2_residual_decile': l20['random']['max_altitude_log2_residual_decile']['macro_f1'],
        'family_guarded': l20['random']['family_guarded']['macro_f1'],
    }

    ablation_results = {20: l20_val}

    for L in [5, 10, 40]:
        results, _ = train_model(L, epochs=20)
        ablation_results[L] = results

    # Save
    out_path = RESULTS_DIR / "prefix_ablation.json"
    # Convert int keys to str for JSON
    with open(out_path, 'w') as f:
        json.dump({str(k): v for k, v in ablation_results.items()}, f, indent=2)

    # Summary
    print("\n" + "="*60)
    print("Prefix Length Ablation (Val Macro-F1)")
    print("="*60)
    print(f"{'L':>4} | {'ST':>8} | {'MA':>8} | {'Family':>8} | {'Avg':>8}")
    print("-"*50)
    for L in [5, 10, 20, 40]:
        r = ablation_results[L]
        avg = np.mean(list(r.values()))
        print(f"{L:4d} | {r['stopping_time_residual_decile']:>8.4f} | "
              f"{r['max_altitude_log2_residual_decile']:>8.4f} | "
              f"{r['family_guarded']:>8.4f} | {avg:>8.4f}")

    print(f"\nSaved to {out_path}")


if __name__ == '__main__':
    main()
