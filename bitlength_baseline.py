#!/usr/bin/env python3
"""
Bit-Length Baseline

Predict residual stopping-time deciles and max-altitude residual deciles
from bit-length alone. This is the trivial baseline — residual targets
should neutralize bit-length as a confounder, so this baseline should
perform poorly.

Evaluate on all 4 splits:
  1. Random split
  2. Bit-length holdout
  3. Residue holdout
  4. Large-number OOD (using OOD sample)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Loading data...", flush=True)
df = pd.read_parquet("data/features_final.parquet")
ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")

# Load splits
splits = {}
for name in ['random', 'bitlength', 'residue']:
    d = np.load(f"data/splits/{name}.npz")
    splits[name] = {k: d[k] for k in d.files}

# Targets
TARGETS = [
    ('stopping_time_residual_decile', 'Stopping Time Residual Decile'),
    ('max_altitude_log2_residual_decile', 'Max Altitude Residual Decile'),
    ('family_guarded', 'Family Label'),
]

# Feature: bit_length only (reshaped for sklearn)
X_all = df[['bit_length']].values.astype(np.float32)


def evaluate(X_train, y_train, X_test, y_test, target_name):
    """Train logistic regression on bit_length, evaluate on test."""
    n_classes = len(np.unique(y_train))

    # For family label (3334 classes), use a faster solver
    if n_classes > 100:
        # Too many classes for full logistic regression — use subsample
        # and report accuracy only
        rng = np.random.RandomState(42)
        if len(X_train) > 500_000:
            idx = rng.choice(len(X_train), 500_000, replace=False)
            X_tr, y_tr = X_train[idx], y_train[idx]
        else:
            X_tr, y_tr = X_train, y_train

        # For 3334 classes, logistic regression from 1 feature is essentially
        # a lookup table. Use a simple nearest-centroid approach instead.
        from sklearn.neighbors import NearestCentroid
        clf = NearestCentroid()
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_test)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    return {
        'macro_f1': round(float(macro_f1), 4),
        'balanced_accuracy': round(float(bal_acc), 4),
        'n_train': int(len(X_train)),
        'n_test': int(len(X_test)),
        'n_classes_train': int(len(np.unique(y_train))),
        'n_classes_test': int(len(np.unique(y_test))),
    }


results = {}

for target_col, target_label in TARGETS:
    print(f"\n{'='*60}", flush=True)
    print(f"Target: {target_label} ({target_col})", flush=True)
    print(f"{'='*60}", flush=True)

    y_all = df[target_col].values

    target_results = {}

    # ── Split 1: Random ──
    print("  Random split...", flush=True)
    train_idx = splits['random']['train']
    test_idx = splits['random']['test']
    r = evaluate(X_all[train_idx], y_all[train_idx],
                 X_all[test_idx], y_all[test_idx], target_col)
    target_results['random'] = r
    print(f"    Macro-F1: {r['macro_f1']:.4f}, Balanced Acc: {r['balanced_accuracy']:.4f}")

    # ── Split 2: Bit-length holdout ──
    print("  Bit-length holdout...", flush=True)
    train_idx = splits['bitlength']['train']
    test_idx = splits['bitlength']['test']
    r = evaluate(X_all[train_idx], y_all[train_idx],
                 X_all[test_idx], y_all[test_idx], target_col)
    target_results['bitlength'] = r
    print(f"    Macro-F1: {r['macro_f1']:.4f}, Balanced Acc: {r['balanced_accuracy']:.4f}")

    # ── Split 3: Residue holdout ──
    print("  Residue holdout...", flush=True)
    train_idx = splits['residue']['train']
    test_idx = splits['residue']['test']
    r = evaluate(X_all[train_idx], y_all[train_idx],
                 X_all[test_idx], y_all[test_idx], target_col)
    target_results['residue'] = r
    print(f"    Macro-F1: {r['macro_f1']:.4f}, Balanced Acc: {r['balanced_accuracy']:.4f}")

    # ── Split 4: Large-number OOD ──
    print("  Large-number OOD...", flush=True)
    # Train on random split train, test on OOD sample
    train_idx = splits['random']['train']
    X_ood = ood[['bit_length']].values.astype(np.float32)

    if target_col == 'family_guarded':
        # OOD uses coalescence_anchor as family label
        y_ood = ood['coalescence_anchor'].values
    elif target_col == 'stopping_time_residual_decile':
        # Need to compute residual deciles for OOD using same bin boundaries
        res_info = json.load(open("results/residual_targets.json"))
        boundaries = res_info['stopping_time_deciles']['boundaries']
        st_ood = ood['stopping_time'].values.astype(np.float64)
        # Compute expected stopping time from poly2 fit
        poly2 = res_info['stopping_time_regression']['poly2']
        coeffs = poly2['coefficients'] + [poly2['intercept']]
        bl_ood = ood['bit_length'].values.astype(np.float64)
        expected = np.polyval(coeffs, bl_ood)
        residual = st_ood - expected
        y_ood = np.digitize(residual, boundaries) - 1
        y_ood = np.clip(y_ood, 0, 9).astype(np.int8)
    elif target_col == 'max_altitude_log2_residual_decile':
        res_info = json.load(open("results/residual_targets.json"))
        boundaries = res_info['max_altitude_log2_deciles']['boundaries']
        poly2 = res_info['max_altitude_log2_regression']['poly2']
        coeffs = poly2['coefficients'] + [poly2['intercept']]
        bl_ood = ood['bit_length'].values.astype(np.float64)
        ma_ood = ood['max_altitude_log2'].values.astype(np.float64)
        expected = np.polyval(coeffs, bl_ood)
        residual = ma_ood - expected
        y_ood = np.digitize(residual, boundaries) - 1
        y_ood = np.clip(y_ood, 0, 9).astype(np.int8)

    r = evaluate(X_all[train_idx], y_all[train_idx], X_ood, y_ood, target_col)
    target_results['ood'] = r
    print(f"    Macro-F1: {r['macro_f1']:.4f}, Balanced Acc: {r['balanced_accuracy']:.4f}")

    results[target_col] = target_results

# ── Save results ──
out = {
    'model': 'bit_length_baseline',
    'description': 'Logistic regression (or NearestCentroid for family) from bit_length alone',
    'feature': 'bit_length',
    'targets': results,
}
out_path = RESULTS_DIR / "bitlength_baseline.json"
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved to {out_path}")

# ── Summary table ──
print("\n" + "="*80)
print("SUMMARY: Bit-Length Baseline")
print("="*80)
print(f"{'Target':<40} {'Random':>10} {'BL Hold':>10} {'Residue':>10} {'OOD':>10}")
print("-"*80)
for target_col, target_label in TARGETS:
    row = results[target_col]
    print(f"{target_label:<40} "
          f"{row['random']['macro_f1']:>10.4f} "
          f"{row['bitlength']['macro_f1']:>10.4f} "
          f"{row['residue']['macro_f1']:>10.4f} "
          f"{row['ood']['macro_f1']:>10.4f}")
print("-"*80)
print("(Macro-F1 scores)")
