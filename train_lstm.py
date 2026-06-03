#!/usr/bin/env python3
"""
LSTM baseline for Collatz orbit prefix classification.

Architecture: 2-layer bidirectional LSTM, hidden_dim=128, mean pooling,
per-target 2-layer MLP heads (same as transformer).
Same tokenization, data, splits, and evaluation as the transformer.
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

from tokenizer import tokenize_batch_from_df, CONFIG as TOK_CONFIG

# ============================================================
# Config
# ============================================================
TRAIN_CONFIG = {
    'prefix_length': 20,
    'batch_size': 512,
    'lr': 3e-4,
    'weight_decay': 1e-4,
    'epochs': 30,
    'warmup_steps': 500,
    'max_train_samples': 1_500_000,
    'max_val_samples': 100_000,
    'seed': 42,
    'hidden_dim': 128,
    'num_layers': 2,
    'dropout': 0.1,
    'bidirectional': True,
    'family_top_k': 100,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

TARGETS = {
    'stopping_time_residual_decile': 10,
    'max_altitude_log2_residual_decile': 10,
    'family_guarded': 101,
}

CHECKPOINT_DIR = Path("checkpoints/lstm")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("results/lstm")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Model
# ============================================================
class CollatzLSTM(nn.Module):
    """
    Bidirectional LSTM for Collatz orbit prefix classification.

    Input: (batch, seq_len, 5) continuous feature tokens (same as transformer).
    Output: classification logits for each target via per-target MLP heads.
    """
    def __init__(self, input_dim=5, hidden_dim=128, num_layers=2,
                 num_classes=None, dropout=0.1, bidirectional=True):
        super().__init__()

        if num_classes is None:
            num_classes = {
                'stopping_time_residual_decile': 10,
                'max_altitude_log2_residual_decile': 10,
                'family_guarded': 101,
            }

        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Project input features to hidden_dim (same as transformer's input_proj)
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        self.norm = nn.LayerNorm(hidden_dim * self.num_directions)
        self.drop = nn.Dropout(dropout)

        # Classification heads — same structure as transformer
        pool_dim = hidden_dim * self.num_directions
        self.heads = nn.ModuleDict()
        for name, nc in num_classes.items():
            self.heads[name] = nn.Sequential(
                nn.Linear(pool_dim, pool_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pool_dim, nc),
            )

    def forward(self, tokens, mask=None, target=None):
        """
        Args:
            tokens: (batch, seq_len, input_dim)
            mask: (batch, seq_len) — 1 for real tokens, 0 for padding
            target: which head to use (str). If None, returns dict of all.
        """
        x = self.input_proj(tokens)  # (B, L, hidden_dim)

        # Pack padded sequences for efficiency
        if mask is not None:
            lengths = mask.sum(dim=1).long().clamp(min=1)  # (B,)
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            output, _ = self.lstm(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
            # output: (B, L', hidden_dim * num_directions)
        else:
            output, _ = self.lstm(x)

        # Mean pool over non-padded positions
        if mask is not None:
            # output may be shorter than original if padded; expand mask
            L_out = output.size(1)
            m = mask[:, :L_out].unsqueeze(-1)  # (B, L_out, 1)
            pooled = (output * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        else:
            pooled = output.mean(dim=1)

        pooled = self.norm(pooled)
        pooled = self.drop(pooled)

        if target is not None:
            return self.heads[target](pooled)
        else:
            return {name: head(pooled) for name, head in self.heads.items()}

    def get_embeddings(self, tokens, mask=None):
        """Get the pooled representation before classification heads."""
        x = self.input_proj(tokens)
        if mask is not None:
            lengths = mask.sum(dim=1).long().clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            output, _ = self.lstm(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
            L_out = output.size(1)
            m = mask[:, :L_out].unsqueeze(-1)
            pooled = (output * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        else:
            output, _ = self.lstm(x)
            pooled = output.mean(dim=1)
        return self.norm(pooled)


# ============================================================
# Dataset (same as transformer)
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
# Data loading (identical to transformer)
# ============================================================
def tokenize_from_indices(indices, features_df, family_mapped, prefix_length):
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


def prepare_data(prefix_length=20, max_train=1_500_000, max_val=100_000):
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
# Training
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


# ============================================================
# Evaluation helpers (streaming, same as eval_transformer_splits.py)
# ============================================================
@torch.no_grad()
def predict_batched(model, tokens, masks, device, batch_size=1024):
    n = len(tokens)
    all_preds = {k: [] for k in TARGETS}
    for i in range(0, n, batch_size):
        t = torch.from_numpy(tokens[i:i+batch_size]).to(device)
        m = torch.from_numpy(masks[i:i+batch_size]).to(device)
        logits = model(t, m)
        for k in TARGETS:
            all_preds[k].append(logits[k].argmax(dim=-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in all_preds.items()}


def evaluate_split(model, prefix_length, split_name, features_df, family_mapped, device):
    """Evaluate on a split's test set, streaming by chunk."""
    splits = np.load(f"data/splits/{split_name}.npz")
    test_idx = splits['test']
    print(f"  Evaluating {len(test_idx):,} test samples (streaming)...", flush=True)

    chunk_size = 100_000
    chunk_ids = np.unique(test_idx // chunk_size)

    all_preds = {k: [] for k in TARGETS}
    all_labels = {k: [] for k in TARGETS}

    for ci, cid in enumerate(chunk_ids):
        chunk_mask = (test_idx // chunk_size) == cid
        local_idx = test_idx[chunk_mask] % chunk_size
        global_idx = test_idx[chunk_mask]

        chunk_df = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
        sub_df = chunk_df.iloc[local_idx]
        tokens, masks = tokenize_batch_from_df(sub_df, prefix_length)
        del chunk_df, sub_df

        preds = predict_batched(model, tokens, masks, device)
        del tokens, masks

        chunk_labels = {
            'stopping_time_residual_decile': features_df.iloc[global_idx]['stopping_time_residual_decile'].values,
            'max_altitude_log2_residual_decile': features_df.iloc[global_idx]['max_altitude_log2_residual_decile'].values,
            'family_guarded': family_mapped[global_idx],
        }

        for k in TARGETS:
            all_preds[k].append(preds[k])
            all_labels[k].append(chunk_labels[k])

        if (ci + 1) % 20 == 0:
            print(f"    Processed {ci+1}/{len(chunk_ids)} chunks...", flush=True)

    results = {}
    for target in TARGETS:
        preds_all = np.concatenate(all_preds[target])
        labels_all = np.concatenate(all_labels[target])
        f1 = f1_score(labels_all, preds_all, average='macro', zero_division=0)
        ba = balanced_accuracy_score(labels_all, preds_all)
        results[target] = {
            'macro_f1': round(float(f1), 4),
            'balanced_accuracy': round(float(ba), 4),
        }
        print(f"    {target}: F1={f1:.4f}, BalAcc={ba:.4f}", flush=True)

    results['n_test'] = int(len(test_idx))
    return results


def compute_odd_orbit_prefix(n, prefix_length=20):
    """Compute odd-only Collatz orbit prefix for a single number."""
    orbit = []
    v2s = []
    x = n if n % 2 == 1 else None
    if x is None:
        while x is None or x % 2 == 0:
            if n == 0:
                return [0]*prefix_length, [0]*prefix_length
            x = n
            while x % 2 == 0:
                x //= 2

    for _ in range(prefix_length):
        if x <= 0:
            orbit.append(0)
            v2s.append(0)
            continue
        orbit.append(int(x))
        y = 3 * x + 1
        v2 = 0
        while y % 2 == 0:
            y //= 2
            v2 += 1
        v2s.append(v2)
        x = y
        if x == 1:
            orbit.append(1)
            v2s.append(0)
            break

    while len(orbit) < prefix_length:
        orbit.append(0)
    while len(v2s) < prefix_length:
        v2s.append(0)

    return orbit[:prefix_length], v2s[:prefix_length]


def tokenize_ood(ood_df, prefix_length=20):
    """Compute orbits and tokenize OOD samples."""
    N = len(ood_df)
    L = prefix_length
    tokens = np.zeros((N, L, TOK_CONFIG['features_per_token']), dtype=np.float32)
    masks = np.zeros((N, L), dtype=np.float32)

    for i, (_, row) in enumerate(ood_df.iterrows()):
        n = int(row['n_str'])
        orbit, v2s = compute_odd_orbit_prefix(n, L)

        for j in range(L):
            val = orbit[j]
            v2 = v2s[j]
            if val <= 0:
                break
            masks[i, j] = 1.0
            tokens[i, j, 0] = np.log2(val) if val > 0 else 0.0
            tokens[i, j, 1] = float(val % 8) / 7.0
            tokens[i, j, 2] = min(v2, 20) / 20.0
            bl = val.bit_length() if isinstance(val, int) else int(val).bit_length()
            tokens[i, j, 3] = float(bl) / 40.0
            hw = bin(val).count('1')
            tokens[i, j, 4] = hw / bl if bl > 0 else 0.0

        if (i + 1) % 10000 == 0:
            print(f"    Tokenized {i+1:,}/{N:,} OOD samples...", flush=True)

    return tokens, masks


def evaluate_ood(model, prefix_length, features_df, family_mapped, device):
    """Evaluate on OOD sample."""
    ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")
    print(f"  Computing orbits + tokenizing {len(ood):,} OOD samples...", flush=True)

    tokens, masks = tokenize_ood(ood, prefix_length)
    print(f"  Predicting...", flush=True)
    preds = predict_batched(model, tokens, masks, device)

    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']
    ood_family = np.array([label_map.get(int(v), OTHER_ID)
                           for v in ood['coalescence_anchor'].values], dtype=np.int64)

    train_bl = features_df['bit_length'].values
    train_st = features_df['stopping_time'].values
    train_ma = features_df['max_altitude_log2'].values

    coeffs_st = np.polyfit(train_bl, train_st, 1)
    coeffs_ma = np.polyfit(train_bl, train_ma, 1)

    ood_bl = ood['bit_length'].values
    ood_st_residual = ood['stopping_time'].values - np.polyval(coeffs_st, ood_bl)
    ood_ma_residual = ood['max_altitude_log2'].values - np.polyval(coeffs_ma, ood_bl)

    train_st_residual = train_st - np.polyval(coeffs_st, train_bl)
    train_ma_residual = train_ma - np.polyval(coeffs_ma, train_bl)
    st_bounds = np.percentile(train_st_residual, np.arange(10, 100, 10))
    ma_bounds = np.percentile(train_ma_residual, np.arange(10, 100, 10))

    ood_st_decile = np.digitize(ood_st_residual, st_bounds)
    ood_ma_decile = np.digitize(ood_ma_residual, ma_bounds)

    labels = {
        'stopping_time_residual_decile': ood_st_decile,
        'max_altitude_log2_residual_decile': ood_ma_decile,
        'family_guarded': ood_family,
    }

    results = {}
    for target in TARGETS:
        f1 = f1_score(labels[target], preds[target], average='macro', zero_division=0)
        ba = balanced_accuracy_score(labels[target], preds[target])
        results[target] = {
            'macro_f1': round(float(f1), 4),
            'balanced_accuracy': round(float(ba), 4),
        }
        print(f"    {target}: F1={f1:.4f}, BalAcc={ba:.4f}", flush=True)

    results['n_test'] = int(len(ood))
    return results


# ============================================================
# Main
# ============================================================
def main():
    cfg = TRAIN_CONFIG
    device = torch.device(cfg['device'])
    print(f"Device: {device}", flush=True)
    print(f"Config: {json.dumps(cfg, indent=2)}", flush=True)

    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    # ---- Phase 1: Train ----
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

    model = CollatzLSTM(
        input_dim=5,
        hidden_dim=cfg['hidden_dim'],
        num_layers=cfg['num_layers'],
        num_classes=TARGETS,
        dropout=cfg['dropout'],
        bidirectional=cfg['bidirectional'],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"LSTM parameters: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                   weight_decay=cfg['weight_decay'])

    total_steps = len(train_loader) * cfg['epochs']
    warmup_steps = cfg['warmup_steps']

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    target_weights = {
        'stopping_time_residual_decile': 1.0,
        'max_altitude_log2_residual_decile': 1.0,
        'family_guarded': 2.0,
    }

    best_val_f1 = -1
    best_epoch = 0
    history = []

    print(f"\nStarting training: {cfg['epochs']} epochs", flush=True)
    print("=" * 80, flush=True)

    for epoch in range(cfg['epochs']):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, target_weights)
        elapsed = time.time() - t0

        val_results = evaluate(model, val_loader, device)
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

        if avg_f1 > best_val_f1:
            best_val_f1 = avg_f1
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_results': val_results,
                'config': cfg,
            }, CHECKPOINT_DIR / "best_model.pt")

        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_results': val_results,
                'config': cfg,
            }, CHECKPOINT_DIR / f"epoch_{epoch+1}.pt")

    print(f"\nBest epoch: {best_epoch}, avg F1: {best_val_f1:.4f}", flush=True)

    torch.save({
        'epoch': cfg['epochs'],
        'model_state_dict': model.state_dict(),
        'val_results': val_results,
        'config': cfg,
    }, CHECKPOINT_DIR / "final_model.pt")

    train_results = {
        'config': cfg,
        'n_params': n_params,
        'best_epoch': best_epoch,
        'best_avg_f1': round(best_val_f1, 4),
        'history': history,
    }
    with open(RESULTS_DIR / "training_history.json", 'w') as f:
        json.dump(train_results, f, indent=2)
    print(f"Saved training history to {RESULTS_DIR}/training_history.json", flush=True)

    # Free training data memory
    del train_ds, val_ds, train_loader, val_loader
    import gc; gc.collect(); torch.cuda.empty_cache()

    # ---- Phase 2: Evaluate on all splits + OOD ----
    print("\n" + "=" * 80, flush=True)
    print("EVALUATION PHASE", flush=True)
    print("=" * 80, flush=True)

    # Reload best model
    ckpt = torch.load(CHECKPOINT_DIR / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    prefix_length = cfg['prefix_length']

    # Load features for labels
    print("Loading features...", flush=True)
    features_df = pd.read_parquet("data/features_final.parquet")

    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']
    family_mapped = np.array([label_map.get(int(v), OTHER_ID)
                              for v in features_df['family_guarded'].values], dtype=np.int64)

    all_results = {}

    for split_name in ['random', 'bitlength', 'residue']:
        print(f"\n{'='*60}", flush=True)
        print(f"Split: {split_name}", flush=True)
        print(f"{'='*60}", flush=True)
        all_results[split_name] = evaluate_split(
            model, prefix_length, split_name, features_df, family_mapped, device)

    print(f"\n{'='*60}", flush=True)
    print(f"OOD Evaluation", flush=True)
    print(f"{'='*60}", flush=True)
    all_results['ood'] = evaluate_ood(model, prefix_length, features_df, family_mapped, device)

    # Save all split results
    out_path = RESULTS_DIR / "all_splits_results.json"
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)

    # Summary table
    print("\n" + "="*70)
    print("LSTM Results Summary (Macro-F1)")
    print("="*70)
    print(f"{'Target':<35} {'Random':>8} {'BL OOD':>8} {'Res OOD':>8} {'LargeOOD':>8}")
    print("-"*70)
    for target in TARGETS:
        vals = [all_results[s][target]['macro_f1'] for s in ['random', 'bitlength', 'residue', 'ood']]
        print(f"{target:<35} {vals[0]:>8.4f} {vals[1]:>8.4f} {vals[2]:>8.4f} {vals[3]:>8.4f}")

    print("\nDone. All results saved.", flush=True)


if __name__ == '__main__':
    main()
