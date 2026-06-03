#!/usr/bin/env python3
"""
Evaluate L=40 full-budget transformer on all splits + OOD.
Mirrors eval_transformer_splits.py but loads the L=40 checkpoint.
"""

import json
import numpy as np
import pandas as pd
import torch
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


def load_model():
    """Load L=40 full-budget checkpoint."""
    ckpt = torch.load(CHECKPOINT_DIR / "ablation_L40_full_best.pt",
                      map_location=DEVICE, weights_only=False)
    cfg = ckpt['config']
    prefix_length = cfg['prefix_length']  # should be 40
    model = CollatzTransformer(
        input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
        num_layers=cfg['num_layers'], num_classes=TARGETS,
        dropout=0.0, max_len=prefix_length + 4,
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded L={prefix_length} model (epoch {ckpt['epoch']})")
    return model, prefix_length


@torch.no_grad()
def predict_batched(model, tokens, masks, batch_size=1024):
    n = len(tokens)
    all_preds = {k: [] for k in TARGETS}
    for i in range(0, n, batch_size):
        t = torch.from_numpy(tokens[i:i+batch_size]).to(DEVICE)
        m = torch.from_numpy(masks[i:i+batch_size]).to(DEVICE)
        logits = model(t, m)
        for k in TARGETS:
            all_preds[k].append(logits[k].argmax(dim=-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in all_preds.items()}


def evaluate_split(model, prefix_length, split_name, features_df, family_mapped):
    """Evaluate on a split's test set, streaming by chunk."""
    splits = np.load(f"data/splits/{split_name}.npz")
    test_idx = splits['test']
    print(f"  {split_name}: {len(test_idx):,} test samples", flush=True)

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

        preds = predict_batched(model, tokens, masks)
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
            print(f"    {ci+1}/{len(chunk_ids)} chunks...", flush=True)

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
        print(f"    {target}: F1={f1:.4f}", flush=True)

    results['n_test'] = int(len(test_idx))
    return results


def compute_odd_orbit_prefix(n, prefix_length=40):
    """Compute odd-only Collatz orbit prefix for a single number."""
    orbit = []
    v2s = []
    x = n if n % 2 == 1 else None
    if x is None:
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


def tokenize_ood(ood_df, prefix_length=40):
    """Compute orbits and tokenize OOD samples."""
    from tokenizer import CONFIG
    N = len(ood_df)
    L = prefix_length
    tokens = np.zeros((N, L, CONFIG['features_per_token']), dtype=np.float32)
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


def evaluate_ood(model, prefix_length, features_df, family_mapped):
    """Evaluate on large-number OOD sample."""
    ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")
    print(f"  OOD: {len(ood):,} samples", flush=True)

    tokens, masks = tokenize_ood(ood, prefix_length)
    preds = predict_batched(model, tokens, masks)

    # Family labels for OOD
    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']
    ood_family = np.array([label_map.get(int(v), OTHER_ID)
                           for v in ood['coalescence_anchor'].values], dtype=np.int64)

    # Re-bin OOD residuals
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
        print(f"    {target}: F1={f1:.4f}", flush=True)

    results['n_test'] = int(len(ood))
    return results


def main():
    print(f"Device: {DEVICE}", flush=True)

    model, prefix_length = load_model()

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
        all_results[split_name] = evaluate_split(
            model, prefix_length, split_name, features_df, family_mapped)

    print(f"\n{'='*60}", flush=True)
    all_results['ood'] = evaluate_ood(model, prefix_length, features_df, family_mapped)

    # Save
    out_path = RESULTS_DIR / "L40_all_splits_results.json"
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)

    # Summary table
    print("\n" + "="*70)
    print("L=40 Transformer Results Summary (Macro-F1)")
    print("="*70)
    print(f"{'Target':<35} {'Random':>8} {'BL OOD':>8} {'Res OOD':>8} {'LargeOOD':>8}")
    print("-"*70)
    for target in TARGETS:
        vals = [all_results[s][target]['macro_f1'] for s in ['random', 'bitlength', 'residue', 'ood']]
        print(f"{target:<35} {vals[0]:>8.4f} {vals[1]:>8.4f} {vals[2]:>8.4f} {vals[3]:>8.4f}")

    # Compare with L=20
    print("\n\nComparison with L=20:")
    print("="*70)
    l20 = json.load(open(RESULTS_DIR / "all_splits_results.json"))
    print(f"{'Target':<35} {'Split':<10} {'L=20':>8} {'L=40':>8} {'Delta':>8}")
    print("-"*70)
    for target in TARGETS:
        for split in ['random', 'bitlength', 'residue', 'ood']:
            v20 = l20[split][target]['macro_f1']
            v40 = all_results[split][target]['macro_f1']
            delta = v40 - v20
            print(f"{target:<35} {split:<10} {v20:>8.4f} {v40:>8.4f} {delta:>+8.4f}")


if __name__ == '__main__':
    main()
