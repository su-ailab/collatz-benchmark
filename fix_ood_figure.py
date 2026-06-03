#!/usr/bin/env python3
"""
Fix OOD degradation figure: add transformer results alongside XGBoost.
Generates a 2-panel figure (ST left, MA right) showing both models'
degradation curves by bit-length (BL 24-40).
"""

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import f1_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tokenizer import CONFIG as TOK_CONFIG
from transformer_model import CollatzTransformer

# ==== Paths ====
RESULTS_DIR = Path("results")
FIG_DIR = Path("figures/ood_pilot")
FIG_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR = Path("checkpoints/transformer")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 150,
})

TARGETS = {
    'stopping_time_residual_decile': 10,
    'max_altitude_log2_residual_decile': 10,
    'family_guarded': 101,
}


def load_transformer():
    """Load best transformer checkpoint."""
    ckpt = torch.load(CHECKPOINT_DIR / "best_model.pt",
                      map_location=DEVICE, weights_only=False)
    cfg = ckpt['config']
    model = CollatzTransformer(
        input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
        num_layers=cfg['num_layers'], num_classes=TARGETS,
        dropout=0.0, max_len=cfg['prefix_length'] + 4,
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, cfg['prefix_length']


def compute_odd_orbit_prefix(n, prefix_length=20):
    """Compute odd-only Collatz orbit prefix for a single number."""
    orbit = []
    v2s = []
    x = n if n % 2 == 1 else None
    if x is None:
        x = n
        while x % 2 == 0:
            x //= 2
        if x == 0:
            return [0] * prefix_length, [0] * prefix_length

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


@torch.no_grad()
def predict_batched(model, tokens, masks, batch_size=1024):
    """Run predictions in batches."""
    n = len(tokens)
    all_preds = {k: [] for k in TARGETS}

    for i in range(0, n, batch_size):
        t = torch.from_numpy(tokens[i:i+batch_size]).to(DEVICE)
        m = torch.from_numpy(masks[i:i+batch_size]).to(DEVICE)
        logits = model(t, m)
        for k in TARGETS:
            all_preds[k].append(logits[k].argmax(dim=-1).cpu().numpy())

    return {k: np.concatenate(v) for k, v in all_preds.items()}


def main():
    print(f"Device: {DEVICE}", flush=True)

    # ---- 1. Load XGBoost per-BL data ----
    with open(RESULTS_DIR / "ood_pilot.json") as f:
        xgb_data = json.load(f)

    xgb_deg = xgb_data['degradation_by_bitlength']
    xgb_bls_st = sorted(xgb_deg['stopping_time'].keys(), key=int)
    xgb_bls_ma = sorted(xgb_deg['max_altitude'].keys(), key=int)

    xgb_st_f1 = [xgb_deg['stopping_time'][bl]['f1'] for bl in xgb_bls_st]
    xgb_ma_f1 = [xgb_deg['max_altitude'][bl]['f1'] for bl in xgb_bls_ma]
    xgb_bls_st_int = [int(bl) for bl in xgb_bls_st]
    xgb_bls_ma_int = [int(bl) for bl in xgb_bls_ma]

    # ---- 2. Compute transformer per-BL OOD ----
    print("Loading transformer model...", flush=True)
    model, prefix_length = load_transformer()
    print(f"  prefix_length={prefix_length}", flush=True)

    print("Loading OOD samples...", flush=True)
    ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")
    print(f"  {len(ood):,} OOD samples", flush=True)

    print("Computing orbits + tokenizing OOD samples...", flush=True)
    tokens, masks = tokenize_ood(ood, prefix_length)

    print("Running transformer predictions...", flush=True)
    preds = predict_batched(model, tokens, masks)

    # ---- 3. Compute OOD residual decile labels (same approach as eval_transformer_splits.py) ----
    print("Loading training data for residual fit...", flush=True)
    features_df = pd.read_parquet("data/features_final.parquet",
                                   columns=['bit_length', 'stopping_time', 'max_altitude_log2'])
    train_bl = features_df['bit_length'].values
    train_st = features_df['stopping_time'].values
    train_ma = features_df['max_altitude_log2'].values

    coeffs_st = np.polyfit(train_bl, train_st, 1)
    coeffs_ma = np.polyfit(train_bl, train_ma, 1)

    train_st_residual = train_st - np.polyval(coeffs_st, train_bl)
    train_ma_residual = train_ma - np.polyval(coeffs_ma, train_bl)
    st_bounds = np.percentile(train_st_residual, np.arange(10, 100, 10))
    ma_bounds = np.percentile(train_ma_residual, np.arange(10, 100, 10))

    del features_df, train_bl, train_st, train_ma, train_st_residual, train_ma_residual

    ood_bl = ood['bit_length'].values
    ood_st_residual = ood['stopping_time'].values - np.polyval(coeffs_st, ood_bl)
    ood_ma_residual = ood['max_altitude_log2'].values - np.polyval(coeffs_ma, ood_bl)

    ood_st_decile = np.digitize(ood_st_residual, st_bounds)
    ood_ma_decile = np.digitize(ood_ma_residual, ma_bounds)

    # ---- 4. Compute transformer F1 by bit-length ----
    print("Computing per-BL transformer metrics...", flush=True)
    unique_bls = sorted(ood['bit_length'].unique())
    tf_st_f1_by_bl = {}
    tf_ma_f1_by_bl = {}

    for bl in unique_bls:
        mask_bl = ood_bl == bl
        n_bl = mask_bl.sum()
        if n_bl < 10:
            continue

        st_f1 = f1_score(ood_st_decile[mask_bl],
                         preds['stopping_time_residual_decile'][mask_bl],
                         average='macro', zero_division=0)
        ma_f1 = f1_score(ood_ma_decile[mask_bl],
                         preds['max_altitude_log2_residual_decile'][mask_bl],
                         average='macro', zero_division=0)

        tf_st_f1_by_bl[bl] = round(float(st_f1), 4)
        tf_ma_f1_by_bl[bl] = round(float(ma_f1), 4)
        print(f"  BL {bl} (n={n_bl}): ST F1={st_f1:.4f}, MA F1={ma_f1:.4f}", flush=True)

    tf_bls = sorted(tf_st_f1_by_bl.keys())
    tf_st_f1_vals = [tf_st_f1_by_bl[bl] for bl in tf_bls]
    tf_ma_f1_vals = [tf_ma_f1_by_bl[bl] for bl in tf_bls]

    # ---- 5. Save transformer per-BL results ----
    tf_per_bl_results = {
        'stopping_time': {str(bl): {'f1': tf_st_f1_by_bl[bl]} for bl in tf_bls},
        'max_altitude': {str(bl): {'f1': tf_ma_f1_by_bl[bl]} for bl in tf_bls},
    }
    out_json = RESULTS_DIR / "transformer" / "ood_degradation_by_bitlength.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(tf_per_bl_results, f, indent=2)
    print(f"Saved transformer per-BL results to {out_json}", flush=True)

    # ---- 6. Generate 2-panel figure ----
    print("Generating figure...", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    # Left panel: Stopping Time
    ax = axes[0]
    ax.plot(xgb_bls_st_int, xgb_st_f1, 'o-', color='#1f77b4', label='XGBoost', linewidth=2, markersize=5)
    ax.plot(tf_bls, tf_st_f1_vals, 's-', color='#ff7f0e', label='Transformer', linewidth=2, markersize=5)
    ax.axvline(x=24, color='red', linestyle='--', alpha=0.7, label='Train boundary (BL=24)')
    ax.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5, label='Chance level')
    ax.set_xlabel('Bit-Length')
    ax.set_ylabel('Macro-F1')
    ax.set_title('Stopping Time (Residual Decile)', fontsize=13)
    ax.legend(fontsize=10, loc='upper right')
    ax.set_xlim(23, 41)
    ax.set_ylim(-0.02, max(max(xgb_st_f1), max(tf_st_f1_vals)) * 1.15 + 0.02)

    # Right panel: Max Altitude
    ax = axes[1]
    ax.plot(xgb_bls_ma_int, xgb_ma_f1, 'o-', color='#1f77b4', label='XGBoost', linewidth=2, markersize=5)
    ax.plot(tf_bls, tf_ma_f1_vals, 's-', color='#ff7f0e', label='Transformer', linewidth=2, markersize=5)
    ax.axvline(x=24, color='red', linestyle='--', alpha=0.7, label='Train boundary (BL=24)')
    ax.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5, label='Chance level')
    ax.set_xlabel('Bit-Length')
    ax.set_ylabel('Macro-F1')
    ax.set_title('Max Altitude (Residual Decile)', fontsize=13)
    ax.legend(fontsize=10, loc='upper right')
    ax.set_xlim(23, 41)
    ax.set_ylim(-0.02, max(max(xgb_ma_f1), max(tf_ma_f1_vals)) * 1.15 + 0.02)

    plt.tight_layout()

    # Save
    pdf_path = FIG_DIR / "ood_degradation_both_models.pdf"
    png_path = FIG_DIR / "ood_degradation_both_models.png"
    fig.savefig(pdf_path, bbox_inches='tight')
    fig.savefig(png_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved figure to {pdf_path} and {png_path}", flush=True)

    # Print summary
    print("\n" + "="*60)
    print("Summary of per-BL OOD F1 scores")
    print("="*60)
    print(f"{'BL':>4} | {'XGB ST':>8} {'TF ST':>8} | {'XGB MA':>8} {'TF MA':>8}")
    print("-"*50)
    all_bls = sorted(set(xgb_bls_st_int) | set(tf_bls))
    for bl in all_bls:
        xst = xgb_deg['stopping_time'].get(str(bl), {}).get('f1', None)
        tst = tf_st_f1_by_bl.get(bl, None)
        xma = xgb_deg['max_altitude'].get(str(bl), {}).get('f1', None)
        tma = tf_ma_f1_by_bl.get(bl, None)
        print(f"{bl:>4} | {xst if xst is not None else '    -':>8} {tst if tst is not None else '    -':>8} | "
              f"{xma if xma is not None else '    -':>8} {tma if tma is not None else '    -':>8}")

    print("\nDone.")


if __name__ == '__main__':
    main()
