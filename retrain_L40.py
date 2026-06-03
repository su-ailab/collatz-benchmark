#!/usr/bin/env python3
"""
Retrain prefix transformer with L=40, FULL training budget (1.5M samples, 30 epochs).
The earlier L=40 ablation used only 500K samples / 20 epochs; this uses the full budget.

Architecture: 4 layers, 128d, 4 heads (~859K params) — same as train_transformer.py.
"""

import json
import time
import numpy as np
import pandas as pd
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import f1_score, balanced_accuracy_score

from tokenizer import tokenize_batch_from_df, CONFIG as TOK_CONFIG
from transformer_model import CollatzTransformer

# ============================================================
# Config — matches train_transformer.py except prefix_length=40
# ============================================================
TRAIN_CONFIG = {
    'prefix_length': 40,
    'batch_size': 512,
    'lr': 3e-4,
    'weight_decay': 1e-4,
    'epochs': 30,
    'warmup_steps': 500,
    'max_train_samples': 1_500_000,
    'max_val_samples': 100_000,
    'seed': 42,
    'd_model': 128,
    'nhead': 4,
    'num_layers': 4,
    'dropout': 0.1,
    'family_top_k': 100,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

TARGETS = {
    'stopping_time_residual_decile': 10,
    'max_altitude_log2_residual_decile': 10,
    'family_guarded': 101,  # top 100 + Other
}

CHECKPOINT_DIR = Path("checkpoints/transformer")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("results/transformer")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Dataset
# ============================================================
class CollatzPrefixDataset(Dataset):
    def __init__(self, tokens, masks, labels):
        self.tokens = torch.from_numpy(tokens)
        self.masks = torch.from_numpy(masks)
        self.labels = {k: torch.from_numpy(v) for k, v in labels.items()}

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        item = {
            'tokens': self.tokens[idx],
            'mask': self.masks[idx],
        }
        for k, v in self.labels.items():
            item[k] = v[idx]
        return item


# ============================================================
# Data loading + stratified sampling (same as train_transformer.py)
# ============================================================
def tokenize_from_indices(indices, features_df, family_mapped, prefix_length):
    """Load orbit data for given indices and tokenize."""
    chunk_size = 100_000
    chunk_ids = np.unique(indices // chunk_size)

    all_tokens = []
    all_masks = []
    all_indices_order = []

    for cid in chunk_ids:
        chunk_mask = (indices // chunk_size) == cid
        local_idx = indices[chunk_mask] % chunk_size

        chunk_df = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
        sub_df = chunk_df.iloc[local_idx]

        tokens, masks = tokenize_batch_from_df(sub_df, prefix_length)
        all_tokens.append(tokens)
        all_masks.append(masks)
        all_indices_order.append(indices[chunk_mask])

    tokens = np.concatenate(all_tokens, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    order_idx = np.concatenate(all_indices_order)

    labels = {
        'stopping_time_residual_decile': features_df.iloc[order_idx]['stopping_time_residual_decile'].values.astype(np.int64),
        'max_altitude_log2_residual_decile': features_df.iloc[order_idx]['max_altitude_log2_residual_decile'].values.astype(np.int64),
        'family_guarded': family_mapped[order_idx],
    }

    return tokens, masks, labels


def prepare_data(prefix_length=40, max_train=1_500_000, max_val=100_000):
    """Prepare train and val datasets with stratified sampling."""
    print("Loading features and labels...", flush=True)
    features_df = pd.read_parquet("data/features_final.parquet")

    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']

    family_raw = features_df['family_guarded'].values
    family_mapped = np.array([label_map.get(int(v), OTHER_ID) for v in family_raw], dtype=np.int64)

    splits = np.load("data/splits/random.npz")
    train_idx = splits['train']
    val_idx = splits['val']

    # Stratified subsample by bit-length
    rng = np.random.RandomState(TRAIN_CONFIG['seed'])
    if len(train_idx) > max_train:
        bl = features_df.iloc[train_idx]['bit_length'].values
        unique_bl = np.unique(bl)
        per_bl = max_train // len(unique_bl)
        selected = []
        for b in unique_bl:
            bl_mask = bl == b
            bl_idx = np.where(bl_mask)[0]
            n_take = min(per_bl, len(bl_idx))
            chosen = rng.choice(bl_idx, n_take, replace=False)
            selected.append(chosen)
        selected = np.concatenate(selected)
        if len(selected) < max_train:
            remaining = np.setdiff1d(np.arange(len(train_idx)), selected)
            extra = rng.choice(remaining, max_train - len(selected), replace=False)
            selected = np.concatenate([selected, extra])
        selected = rng.permutation(selected[:max_train])
        train_idx_sub = train_idx[selected]
        print(f"  Stratified subsample: {len(train_idx_sub):,} from {len(train_idx):,}", flush=True)
    else:
        train_idx_sub = train_idx

    if len(val_idx) > max_val:
        val_idx = val_idx[rng.choice(len(val_idx), max_val, replace=False)]

    print("  Tokenizing train set...", flush=True)
    train_tokens, train_masks, train_labels = tokenize_from_indices(
        train_idx_sub, features_df, family_mapped, prefix_length)

    print("  Tokenizing val set...", flush=True)
    val_tokens, val_masks, val_labels = tokenize_from_indices(
        val_idx, features_df, family_mapped, prefix_length)

    train_ds = CollatzPrefixDataset(train_tokens, train_masks, train_labels)
    val_ds = CollatzPrefixDataset(val_tokens, val_masks, val_labels)

    return train_ds, val_ds


# ============================================================
# Training loop
# ============================================================
def train_one_epoch(model, loader, optimizer, scheduler, device, target_weights):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in loader:
        tokens = batch['tokens'].to(device)
        mask = batch['mask'].to(device)

        optimizer.zero_grad()
        logits_dict = model(tokens, mask)

        loss = 0
        for target_name, logits in logits_dict.items():
            labels = batch[target_name].to(device)
            w = target_weights.get(target_name, 1.0)
            loss += w * F.cross_entropy(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = {k: [] for k in TARGETS}
    all_labels = {k: [] for k in TARGETS}

    for batch in loader:
        tokens = batch['tokens'].to(device)
        mask = batch['mask'].to(device)

        logits_dict = model(tokens, mask)
        for target_name in TARGETS:
            preds = logits_dict[target_name].argmax(dim=-1).cpu().numpy()
            labels = batch[target_name].numpy()
            all_preds[target_name].append(preds)
            all_labels[target_name].append(labels)

    results = {}
    for target_name in TARGETS:
        preds = np.concatenate(all_preds[target_name])
        labels = np.concatenate(all_labels[target_name])
        f1 = f1_score(labels, preds, average='macro', zero_division=0)
        ba = balanced_accuracy_score(labels, preds)
        results[target_name] = {'macro_f1': round(float(f1), 4), 'balanced_accuracy': round(float(ba), 4)}

    return results


def main():
    cfg = TRAIN_CONFIG
    device = torch.device(cfg['device'])
    print(f"Device: {device}", flush=True)
    print(f"Config: prefix_length={cfg['prefix_length']}, "
          f"max_train={cfg['max_train_samples']:,}, epochs={cfg['epochs']}", flush=True)

    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    # Load data
    train_ds, val_ds = prepare_data(
        prefix_length=cfg['prefix_length'],
        max_train=cfg['max_train_samples'],
        max_val=cfg['max_val_samples'],
    )
    print(f"Train: {len(train_ds):,}, Val: {len(val_ds):,}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size']*2, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Model — same architecture as L=20 baseline, just max_len adjusted
    model = CollatzTransformer(
        input_dim=5,
        d_model=cfg['d_model'],
        nhead=cfg['nhead'],
        num_layers=cfg['num_layers'],
        num_classes=TARGETS,
        dropout=cfg['dropout'],
        max_len=cfg['prefix_length'] + 4,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                   weight_decay=cfg['weight_decay'])

    # Linear warmup + cosine decay
    total_steps = len(train_loader) * cfg['epochs']
    warmup_steps = cfg['warmup_steps']

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Target weights: family 2x (same as baseline)
    target_weights = {
        'stopping_time_residual_decile': 1.0,
        'max_altitude_log2_residual_decile': 1.0,
        'family_guarded': 2.0,
    }

    # Training
    best_val_f1 = -1
    best_epoch = 0
    history = []

    checkpoint_path = CHECKPOINT_DIR / "ablation_L40_full_best.pt"

    print(f"\nStarting training: {cfg['epochs']} epochs, {len(train_loader)} steps/epoch", flush=True)
    print("=" * 80, flush=True)

    for epoch in range(cfg['epochs']):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, target_weights)
        elapsed = time.time() - t0

        # Evaluate
        val_results = evaluate(model, val_loader, device)

        # Composite metric: average F1 across targets
        avg_f1 = np.mean([v['macro_f1'] for v in val_results.values()])

        epoch_info = {
            'epoch': epoch + 1,
            'train_loss': round(train_loss, 4),
            'val_results': val_results,
            'avg_val_f1': round(float(avg_f1), 4),
            'lr': round(optimizer.param_groups[0]['lr'], 6),
            'time_s': round(elapsed, 1),
        }
        history.append(epoch_info)

        st_f1 = val_results['stopping_time_residual_decile']['macro_f1']
        ma_f1 = val_results['max_altitude_log2_residual_decile']['macro_f1']
        fam_f1 = val_results['family_guarded']['macro_f1']
        print(f"Epoch {epoch+1:2d}/{cfg['epochs']} | loss={train_loss:.4f} | "
              f"ST={st_f1:.4f} MA={ma_f1:.4f} Fam={fam_f1:.4f} | "
              f"avg={avg_f1:.4f} | lr={optimizer.param_groups[0]['lr']:.6f} | "
              f"{elapsed:.1f}s", flush=True)

        # Save best
        if avg_f1 > best_val_f1:
            best_val_f1 = avg_f1
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_results': val_results,
                'config': cfg,
            }, checkpoint_path)
            print(f"  -> New best! Saved to {checkpoint_path}", flush=True)

    print(f"\nBest epoch: {best_epoch}, avg F1: {best_val_f1:.4f}", flush=True)

    # ============================================================
    # Final evaluation: reload best model and report
    # ============================================================
    print("\nReloading best model for final evaluation...", flush=True)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    final_val = evaluate(model, val_loader, device)

    st_f1 = final_val['stopping_time_residual_decile']['macro_f1']
    ma_f1 = final_val['max_altitude_log2_residual_decile']['macro_f1']
    fam_f1 = final_val['family_guarded']['macro_f1']
    avg_f1_final = np.mean([v['macro_f1'] for v in final_val.values()])

    print(f"\n{'='*60}", flush=True)
    print(f"FINAL RESULTS (best model, epoch {best_epoch}):", flush=True)
    print(f"  Stopping Time F1:   {st_f1:.4f}", flush=True)
    print(f"  Max Altitude F1:    {ma_f1:.4f}", flush=True)
    print(f"  Family F1:          {fam_f1:.4f}", flush=True)
    print(f"  Average F1:         {avg_f1_final:.4f}", flush=True)
    print(f"{'='*60}", flush=True)

    # Save results
    results = {
        'config': cfg,
        'n_params': n_params,
        'best_epoch': best_epoch,
        'best_avg_f1': round(float(best_val_f1), 4),
        'final_val_results': final_val,
        'final_metrics': {
            'stopping_time_residual_decile_f1': st_f1,
            'max_altitude_log2_residual_decile_f1': ma_f1,
            'family_guarded_f1': fam_f1,
            'avg_f1': round(float(avg_f1_final), 4),
        },
        'history': history,
        'checkpoint_path': str(checkpoint_path),
    }

    results_path = RESULTS_DIR / "L40_full_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved results to {results_path}")
    print(f"Saved best checkpoint to {checkpoint_path}")
    print("Done.")


if __name__ == '__main__':
    main()
