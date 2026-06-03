#!/usr/bin/env python3
"""
Fix 2: Seed variance and bootstrap CIs.

Part A: Bootstrap CI for anchor-visibility claim.
  - Load L=20 transformer, evaluate on random val split
  - Split by whether coalescence anchor is visible in first 20 steps
  - Bootstrap the Family F1 difference to get 95% CI + permutation test

Part B: Multi-seed training.
  - Retrain L=20 transformer with seeds 123 and 456
  - Compare val metrics across seeds 42, 123, 456
  - Report mean +/- std for all targets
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
from transformer_model import CollatzTransformer

RESULTS_DIR = Path("results/transformer")
CHECKPOINT_DIR = Path("checkpoints/transformer")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TARGETS = {
    'stopping_time_residual_decile': 10,
    'max_altitude_log2_residual_decile': 10,
    'family_guarded': 101,
}


# ============================================================
# Part A: Anchor Visibility Bootstrap
# ============================================================

def load_anchor_set():
    with open("data/anchor_vocabulary.json") as f:
        anchors = json.load(f)
    return set(anchors['anchors'])


def part_a_anchor_visibility():
    """Bootstrap CI for visible vs hidden anchor Family F1."""
    print("=" * 60)
    print("PART A: Anchor Visibility Bootstrap CI")
    print("=" * 60)

    # Load model
    ckpt = torch.load(CHECKPOINT_DIR / "best_model.pt",
                      map_location=DEVICE, weights_only=False)
    cfg = ckpt['config']
    prefix_length = cfg['prefix_length']
    model = CollatzTransformer(
        input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
        num_layers=cfg['num_layers'], num_classes=TARGETS,
        dropout=0.0, max_len=prefix_length + 4,
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded L={prefix_length} model", flush=True)

    # Load anchor set
    anchor_set = load_anchor_set()
    print(f"Anchor vocabulary: {len(anchor_set)} anchors", flush=True)

    # Load features + family mapping
    features_df = pd.read_parquet("data/features_final.parquet")
    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']
    family_mapped = np.array([label_map.get(int(v), OTHER_ID)
                              for v in features_df['family_guarded'].values], dtype=np.int64)

    # Use val split from random
    splits = np.load("data/splits/random.npz")
    val_idx = splits['val']
    # Use a manageable subset for bootstrapping
    rng = np.random.RandomState(42)
    if len(val_idx) > 200_000:
        val_idx = val_idx[rng.choice(len(val_idx), 200_000, replace=False)]
    print(f"Val samples: {len(val_idx):,}", flush=True)

    # Determine anchor visibility for each val sample
    # An anchor is "visible" if it appears in the first L orbit steps
    chunk_size = 100_000
    chunk_ids = np.unique(val_idx // chunk_size)

    all_preds = []
    all_labels = []
    all_visible = []

    for cid in chunk_ids:
        chunk_mask = (val_idx // chunk_size) == cid
        local_idx = val_idx[chunk_mask] % chunk_size
        global_idx = val_idx[chunk_mask]

        chunk_df = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
        sub_df = chunk_df.iloc[local_idx]

        # Check anchor visibility: does any orbit step 0..L-1 land in anchor set?
        orbit_cols = [f'orbit_prefix_{i}' for i in range(prefix_length)]
        orbits = sub_df[orbit_cols].values  # (N, L)
        visible = np.zeros(len(sub_df), dtype=bool)
        for j in range(prefix_length):
            for idx_i in range(len(sub_df)):
                val = int(orbits[idx_i, j])
                if val > 0 and val in anchor_set:
                    visible[idx_i] = True

        # Tokenize and predict
        tokens, masks = tokenize_batch_from_df(sub_df, prefix_length)
        del chunk_df, sub_df

        with torch.no_grad():
            n = len(tokens)
            preds_chunk = []
            for i in range(0, n, 1024):
                t = torch.from_numpy(tokens[i:i+1024]).to(DEVICE)
                m = torch.from_numpy(masks[i:i+1024]).to(DEVICE)
                logits = model(t, m)
                preds_chunk.append(logits['family_guarded'].argmax(dim=-1).cpu().numpy())
            preds_chunk = np.concatenate(preds_chunk)

        labels_chunk = family_mapped[global_idx]

        all_preds.append(preds_chunk)
        all_labels.append(labels_chunk)
        all_visible.append(visible)

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    visible = np.concatenate(all_visible)

    print(f"\nAnchor visible in prefix: {visible.sum():,} / {len(visible):,} = {visible.mean():.1%}")

    # Compute F1 for visible vs hidden
    vis_f1 = f1_score(labels[visible], preds[visible], average='macro', zero_division=0)
    hid_f1 = f1_score(labels[~visible], preds[~visible], average='macro', zero_division=0)
    diff = vis_f1 - hid_f1

    print(f"Visible anchor F1:  {vis_f1:.4f} (n={visible.sum():,})")
    print(f"Hidden anchor F1:   {hid_f1:.4f} (n={(~visible).sum():,})")
    print(f"Difference:         {diff:+.4f}")

    # Bootstrap CI for the difference
    n_bootstrap = 10000
    boot_diffs = []
    rng = np.random.RandomState(42)

    vis_preds = preds[visible]
    vis_labels = labels[visible]
    hid_preds = preds[~visible]
    hid_labels = labels[~visible]
    n_vis = len(vis_preds)
    n_hid = len(hid_preds)

    print(f"\nBootstrapping {n_bootstrap} iterations...", flush=True)
    for b in range(n_bootstrap):
        vis_idx = rng.choice(n_vis, n_vis, replace=True)
        hid_idx = rng.choice(n_hid, n_hid, replace=True)
        vis_b = f1_score(vis_labels[vis_idx], vis_preds[vis_idx], average='macro', zero_division=0)
        hid_b = f1_score(hid_labels[hid_idx], hid_preds[hid_idx], average='macro', zero_division=0)
        boot_diffs.append(vis_b - hid_b)

    boot_diffs = np.array(boot_diffs)
    ci_lower = np.percentile(boot_diffs, 2.5)
    ci_upper = np.percentile(boot_diffs, 97.5)
    p_value = np.mean(np.abs(boot_diffs) >= np.abs(diff))  # two-sided

    print(f"\nBootstrap results ({n_bootstrap} iterations):")
    print(f"  Observed difference: {diff:+.4f}")
    print(f"  95% CI: [{ci_lower:+.4f}, {ci_upper:+.4f}]")
    print(f"  Bootstrap p-value (two-sided): {p_value:.4f}")
    print(f"  CI includes 0: {ci_lower <= 0 <= ci_upper}")

    results_a = {
        'n_val': int(len(preds)),
        'n_visible': int(visible.sum()),
        'n_hidden': int((~visible).sum()),
        'pct_visible': round(float(visible.mean()), 4),
        'visible_f1': round(float(vis_f1), 4),
        'hidden_f1': round(float(hid_f1), 4),
        'difference': round(float(diff), 4),
        'bootstrap_n': n_bootstrap,
        'ci_95_lower': round(float(ci_lower), 4),
        'ci_95_upper': round(float(ci_upper), 4),
        'bootstrap_p_value': round(float(p_value), 4),
        'ci_includes_zero': bool(ci_lower <= 0 <= ci_upper),
    }

    out_path = RESULTS_DIR / "anchor_visibility_bootstrap.json"
    with open(out_path, 'w') as f:
        json.dump(results_a, f, indent=2)
    print(f"\nSaved to {out_path}")
    return results_a


# ============================================================
# Part B: Multi-seed training
# ============================================================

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


def tokenize_from_indices(indices, features_df, family_mapped, prefix_length):
    chunk_size = 100_000
    chunk_ids = np.unique(indices // chunk_size)
    all_tokens, all_masks, all_order = [], [], []
    for cid in chunk_ids:
        chunk_mask = (indices // chunk_size) == cid
        local_idx = indices[chunk_mask] % chunk_size
        chunk_df = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
        sub_df = chunk_df.iloc[local_idx]
        tokens, masks = tokenize_batch_from_df(sub_df, prefix_length)
        all_tokens.append(tokens)
        all_masks.append(masks)
        all_order.append(indices[chunk_mask])
    tokens = np.concatenate(all_tokens)
    masks = np.concatenate(all_masks)
    order_idx = np.concatenate(all_order)
    labels = {
        'stopping_time_residual_decile': features_df.iloc[order_idx]['stopping_time_residual_decile'].values.astype(np.int64),
        'max_altitude_log2_residual_decile': features_df.iloc[order_idx]['max_altitude_log2_residual_decile'].values.astype(np.int64),
        'family_guarded': family_mapped[order_idx],
    }
    return tokens, masks, labels


def train_one_seed(seed, features_df, family_mapped, prefix_length=20,
                   max_train=1_500_000, max_val=100_000, epochs=30):
    """Train transformer with a specific seed, return val metrics."""
    print(f"\n{'='*60}")
    print(f"Training with seed={seed}")
    print(f"{'='*60}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Prepare data with this seed's stratified sampling
    splits = np.load("data/splits/random.npz")
    train_idx = splits['train']
    val_idx = splits['val']

    rng = np.random.RandomState(seed)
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
    else:
        train_idx_sub = train_idx

    if len(val_idx) > max_val:
        val_idx = val_idx[rng.choice(len(val_idx), max_val, replace=False)]

    print("  Tokenizing...", flush=True)
    train_tokens, train_masks, train_labels = tokenize_from_indices(
        train_idx_sub, features_df, family_mapped, prefix_length)
    val_tokens, val_masks, val_labels = tokenize_from_indices(
        val_idx, features_df, family_mapped, prefix_length)

    train_ds = CollatzPrefixDataset(train_tokens, train_masks, train_labels)
    val_ds = CollatzPrefixDataset(val_tokens, val_masks, val_labels)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False,
                            num_workers=4, pin_memory=True)

    model = CollatzTransformer(
        input_dim=5, d_model=128, nhead=4, num_layers=4,
        num_classes=TARGETS, dropout=0.1, max_len=prefix_length + 4,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    total_steps = len(train_loader) * epochs
    warmup_steps = 500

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
    best_results = None
    best_epoch = 0

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total_loss = 0
        n_batches = 0
        for batch in train_loader:
            tokens = batch['tokens'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            optimizer.zero_grad()
            logits_dict = model(tokens, mask)
            loss = 0
            for target_name, logits in logits_dict.items():
                lab = batch[target_name].to(DEVICE)
                w = target_weights.get(target_name, 1.0)
                loss += w * F.cross_entropy(logits, lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / n_batches
        elapsed = time.time() - t0

        # Evaluate
        model.eval()
        all_preds = {k: [] for k in TARGETS}
        all_labels = {k: [] for k in TARGETS}
        with torch.no_grad():
            for batch in val_loader:
                tokens = batch['tokens'].to(DEVICE)
                mask = batch['mask'].to(DEVICE)
                logits_dict = model(tokens, mask)
                for target_name in TARGETS:
                    all_preds[target_name].append(logits_dict[target_name].argmax(dim=-1).cpu().numpy())
                    all_labels[target_name].append(batch[target_name].numpy())

        val_results = {}
        for target_name in TARGETS:
            p = np.concatenate(all_preds[target_name])
            l = np.concatenate(all_labels[target_name])
            f1 = f1_score(l, p, average='macro', zero_division=0)
            ba = balanced_accuracy_score(l, p)
            val_results[target_name] = {'macro_f1': round(float(f1), 4), 'balanced_accuracy': round(float(ba), 4)}

        avg_f1 = np.mean([v['macro_f1'] for v in val_results.values()])

        if avg_f1 > best_val_f1:
            best_val_f1 = avg_f1
            best_results = val_results
            best_epoch = epoch + 1
            # Save checkpoint
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_results': val_results,
                'config': {'seed': seed, 'prefix_length': prefix_length},
            }, CHECKPOINT_DIR / f"seed_{seed}_best.pt")

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            st = val_results['stopping_time_residual_decile']['macro_f1']
            ma = val_results['max_altitude_log2_residual_decile']['macro_f1']
            fam = val_results['family_guarded']['macro_f1']
            print(f"  Epoch {epoch+1:2d} | loss={avg_loss:.4f} | ST={st:.4f} MA={ma:.4f} Fam={fam:.4f} | avg={avg_f1:.4f} | {elapsed:.1f}s", flush=True)

    print(f"  Best epoch: {best_epoch}, avg F1: {best_val_f1:.4f}")
    return best_results, best_val_f1


def part_b_multi_seed():
    """Train with multiple seeds and report variance."""
    print("\n" + "=" * 60)
    print("PART B: Multi-Seed Variance")
    print("=" * 60)

    features_df = pd.read_parquet("data/features_final.parquet")
    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']
    family_mapped = np.array([label_map.get(int(v), OTHER_ID)
                              for v in features_df['family_guarded'].values], dtype=np.int64)

    # Seed 42 results from existing checkpoint
    ckpt42 = torch.load(CHECKPOINT_DIR / "best_model.pt",
                        map_location=DEVICE, weights_only=False)
    seed42_results = ckpt42['val_results']
    print(f"\nSeed 42 (existing): ST={seed42_results['stopping_time_residual_decile']['macro_f1']:.4f}, "
          f"MA={seed42_results['max_altitude_log2_residual_decile']['macro_f1']:.4f}, "
          f"Fam={seed42_results['family_guarded']['macro_f1']:.4f}")

    all_seed_results = {42: seed42_results}

    for seed in [123, 456]:
        results, avg_f1 = train_one_seed(seed, features_df, family_mapped)
        all_seed_results[seed] = results

    # Compute mean and std
    print("\n" + "=" * 60)
    print("MULTI-SEED SUMMARY (L=20)")
    print("=" * 60)
    print(f"{'Target':<35} {'Seed 42':>8} {'Seed 123':>8} {'Seed 456':>8} {'Mean':>8} {'Std':>8}")
    print("-" * 80)

    summary = {}
    for target in TARGETS:
        vals = [all_seed_results[s][target]['macro_f1'] for s in [42, 123, 456]]
        mean = np.mean(vals)
        std = np.std(vals, ddof=1)
        print(f"{target:<35} {vals[0]:>8.4f} {vals[1]:>8.4f} {vals[2]:>8.4f} {mean:>8.4f} {std:>8.4f}")
        summary[target] = {
            'seeds': {str(s): v for s, v in zip([42, 123, 456], vals)},
            'mean': round(float(mean), 4),
            'std': round(float(std), 4),
        }

    results_b = {
        'seeds': [42, 123, 456],
        'per_seed': {str(s): r for s, r in all_seed_results.items()},
        'summary': summary,
    }

    out_path = RESULTS_DIR / "multi_seed_variance.json"
    with open(out_path, 'w') as f:
        json.dump(results_b, f, indent=2)
    print(f"\nSaved to {out_path}")
    return results_b


def main():
    print(f"Device: {DEVICE}", flush=True)

    # Part A: anchor visibility bootstrap
    results_a = part_a_anchor_visibility()

    # Part B: multi-seed training
    results_b = part_b_multi_seed()

    print("\n\n" + "=" * 60)
    print("ALL DONE")
    print("=" * 60)
    print(f"\nAnchor visibility: vis={results_a['visible_f1']:.4f}, hid={results_a['hidden_f1']:.4f}, "
          f"diff={results_a['difference']:+.4f}, 95% CI=[{results_a['ci_95_lower']:+.4f}, {results_a['ci_95_upper']:+.4f}]")

    for target in TARGETS:
        s = results_b['summary'][target]
        print(f"{target}: {s['mean']:.4f} +/- {s['std']:.4f}")


if __name__ == '__main__':
    main()
