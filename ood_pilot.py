#!/usr/bin/env python3
"""
Large-Number OOD Pilot
Run XGBoost on pre-registered OOD sample (BL 24-40).
Evaluate on both raw targets and properly re-binned residuals.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import (f1_score, balanced_accuracy_score,
                             mean_absolute_error, r2_score)

RESULTS_DIR = Path("results")
FIG_DIR = Path("figures/ood_pilot")
FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    'bit_length', 'log2_n', 'hamming_weight', 'trailing_zeros',
    'longest_run_ones', 'mod_4', 'mod_8', 'mod_16', 'mod_32',
    'mod_3', 'mod_9', 'mod_27', 'v2_3n_plus_1',
]

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 150,
})

print("Loading data...", flush=True)
df_train = pd.read_parquet("data/features_final.parquet")
ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")

X_ood = ood[FEATURE_COLS].values.astype(np.float32)

results = {}

# ============================================================
# 1. Raw Stopping Time — Regression approach
# ============================================================
print("\n=== Raw Stopping Time Analysis ===", flush=True)

# Fit simple regression: stopping_time ~ f(bit_length) on training data
from numpy.polynomial import polynomial as P
train_bl = df_train['bit_length'].values
train_st = df_train['stopping_time'].values

# Linear fit
coeffs_lin = np.polyfit(train_bl, train_st, 1)
# Quadratic fit
coeffs_quad = np.polyfit(train_bl, train_st, 2)

# Apply to OOD
ood_bl = ood['bit_length'].values
ood_st = ood['stopping_time'].values

pred_lin = np.polyval(coeffs_lin, ood_bl)
pred_quad = np.polyval(coeffs_quad, ood_bl)

mae_lin = mean_absolute_error(ood_st, pred_lin)
mae_quad = mean_absolute_error(ood_st, pred_quad)
r2_lin = r2_score(ood_st, pred_lin)
r2_quad = r2_score(ood_st, pred_quad)

print(f"  Linear regression on OOD: MAE={mae_lin:.2f}, R²={r2_lin:.4f}")
print(f"  Quadratic regression on OOD: MAE={mae_quad:.2f}, R²={r2_quad:.4f}")

# Compute OOD residuals using training-fit regression
ood_st_residual = ood_st - pred_lin

# Bin into deciles using training residual distribution
train_st_residual = train_st - np.polyval(coeffs_lin, train_bl)
train_decile_boundaries = np.percentile(train_st_residual, np.arange(10, 100, 10))

ood_st_decile = np.digitize(ood_st_residual, train_decile_boundaries)
print(f"  OOD residual decile distribution: {np.bincount(ood_st_decile, minlength=10)}")

results['stopping_time_raw'] = {
    'linear_mae': round(float(mae_lin), 2),
    'linear_r2': round(float(r2_lin), 4),
    'quad_mae': round(float(mae_quad), 2),
    'quad_r2': round(float(r2_quad), 4),
    'ood_residual_mean': round(float(ood_st_residual.mean()), 2),
    'ood_residual_std': round(float(ood_st_residual.std()), 2),
}

# ============================================================
# 2. XGBoost on raw stopping time deciles (re-binned for OOD)
# ============================================================
print("\n=== XGBoost Stopping Time Residual — Re-binned OOD ===", flush=True)

model_path = Path("results/xgboost/model_stop_res_decile_random.json")
booster_st = xgb.Booster()
booster_st.load_model(str(model_path))

dmat_ood = xgb.DMatrix(X_ood)
pred_raw = booster_st.predict(dmat_ood)
if pred_raw.ndim == 1 and len(pred_raw) == len(X_ood):
    # Booster returns class labels directly
    y_pred_st = pred_raw.astype(int)
else:
    y_pred_st = np.argmax(pred_raw.reshape(len(X_ood), -1), axis=1)

# Use re-binned OOD labels
y_true_st = ood_st_decile
macro_f1_st = f1_score(y_true_st, y_pred_st, average='macro', zero_division=0)
bal_acc_st = balanced_accuracy_score(y_true_st, y_pred_st)

print(f"  OOD Re-binned Macro-F1: {macro_f1_st:.4f}, Balanced Acc: {bal_acc_st:.4f}")
print(f"  True decile dist: {np.bincount(y_true_st, minlength=10)}")
print(f"  Pred decile dist: {np.bincount(y_pred_st, minlength=10)}")

results['stopping_time_xgb_ood'] = {
    'macro_f1_rebinned': round(float(macro_f1_st), 4),
    'balanced_accuracy_rebinned': round(float(bal_acc_st), 4),
    'true_dist': np.bincount(y_true_st, minlength=10).tolist(),
    'pred_dist': np.bincount(y_pred_st, minlength=10).tolist(),
}

# ============================================================
# 3. Max Altitude — same treatment
# ============================================================
print("\n=== Raw Max Altitude Analysis ===", flush=True)

train_ma = df_train['max_altitude_log2'].values
ood_ma = ood['max_altitude_log2'].values

coeffs_lin_ma = np.polyfit(train_bl, train_ma, 1)
coeffs_quad_ma = np.polyfit(train_bl, train_ma, 2)

pred_lin_ma = np.polyval(coeffs_lin_ma, ood_bl)
pred_quad_ma = np.polyval(coeffs_quad_ma, ood_bl)

mae_lin_ma = mean_absolute_error(ood_ma, pred_lin_ma)
mae_quad_ma = mean_absolute_error(ood_ma, pred_quad_ma)
r2_lin_ma = r2_score(ood_ma, pred_lin_ma)
r2_quad_ma = r2_score(ood_ma, pred_quad_ma)

print(f"  Linear regression on OOD: MAE={mae_lin_ma:.2f}, R²={r2_lin_ma:.4f}")
print(f"  Quadratic regression on OOD: MAE={mae_quad_ma:.2f}, R²={r2_quad_ma:.4f}")

ood_ma_residual = ood_ma - pred_lin_ma
train_ma_residual = train_ma - np.polyval(coeffs_lin_ma, train_bl)
train_ma_decile_boundaries = np.percentile(train_ma_residual, np.arange(10, 100, 10))

ood_ma_decile = np.digitize(ood_ma_residual, train_ma_decile_boundaries)
print(f"  OOD residual decile distribution: {np.bincount(ood_ma_decile, minlength=10)}")

results['max_altitude_raw'] = {
    'linear_mae': round(float(mae_lin_ma), 2),
    'linear_r2': round(float(r2_lin_ma), 4),
    'quad_mae': round(float(mae_quad_ma), 2),
    'quad_r2': round(float(r2_quad_ma), 4),
    'ood_residual_mean': round(float(ood_ma_residual.mean()), 2),
    'ood_residual_std': round(float(ood_ma_residual.std()), 2),
}

print("\n=== XGBoost Max Altitude Residual — Re-binned OOD ===", flush=True)

model_path_ma = Path("results/xgboost/model_max_alt_res_decile_random.json")
booster_ma = xgb.Booster()
booster_ma.load_model(str(model_path_ma))

pred_raw_ma = booster_ma.predict(dmat_ood)
if pred_raw_ma.ndim == 1 and len(pred_raw_ma) == len(X_ood):
    y_pred_ma = pred_raw_ma.astype(int)
else:
    y_pred_ma = np.argmax(pred_raw_ma.reshape(len(X_ood), -1), axis=1)

y_true_ma = ood_ma_decile
macro_f1_ma = f1_score(y_true_ma, y_pred_ma, average='macro', zero_division=0)
bal_acc_ma = balanced_accuracy_score(y_true_ma, y_pred_ma)

print(f"  OOD Re-binned Macro-F1: {macro_f1_ma:.4f}, Balanced Acc: {bal_acc_ma:.4f}")
print(f"  True decile dist: {np.bincount(y_true_ma, minlength=10)}")
print(f"  Pred decile dist: {np.bincount(y_pred_ma, minlength=10)}")

results['max_altitude_xgb_ood'] = {
    'macro_f1_rebinned': round(float(macro_f1_ma), 4),
    'balanced_accuracy_rebinned': round(float(bal_acc_ma), 4),
    'true_dist': np.bincount(y_true_ma, minlength=10).tolist(),
    'pred_dist': np.bincount(y_pred_ma, minlength=10).tolist(),
}

# ============================================================
# 4. Degradation by bit-length bucket
# ============================================================
print("\n=== Degradation by Bit-Length ===", flush=True)

bl_buckets = sorted(ood['bit_length'].unique())
degradation = {'stopping_time': {}, 'max_altitude': {}}

for bl in bl_buckets:
    mask = ood_bl == bl
    n = mask.sum()
    if n < 20:
        continue

    # Stopping time
    f1_st_bl = f1_score(y_true_st[mask], y_pred_st[mask], average='macro', zero_division=0)
    # Max altitude
    f1_ma_bl = f1_score(y_true_ma[mask], y_pred_ma[mask], average='macro', zero_division=0)

    degradation['stopping_time'][int(bl)] = {'f1': round(float(f1_st_bl), 4), 'n': int(n)}
    degradation['max_altitude'][int(bl)] = {'f1': round(float(f1_ma_bl), 4), 'n': int(n)}

print("  BL | ST F1  | MA F1  | n")
print("  ---|--------|--------|------")
for bl in sorted(degradation['stopping_time'].keys()):
    st = degradation['stopping_time'][bl]
    ma = degradation['max_altitude'][bl]
    print(f"  {bl:2d} | {st['f1']:.4f} | {ma['f1']:.4f} | {st['n']:,}")

results['degradation_by_bitlength'] = degradation

# ============================================================
# 5. Plots
# ============================================================
print("\n=== Generating plots ===", flush=True)

# Degradation curve
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

bl_list = sorted(degradation['stopping_time'].keys())
st_f1s = [degradation['stopping_time'][bl]['f1'] for bl in bl_list]
ma_f1s = [degradation['max_altitude'][bl]['f1'] for bl in bl_list]

axes[0].plot(bl_list, st_f1s, 'o-', color='#4C72B0', label='Stopping Time Resid.')
axes[0].axhline(y=0.1, color='gray', linestyle='--', alpha=0.5, label='Chance (10 classes)')
axes[0].axvline(x=24, color='red', linestyle=':', alpha=0.5, label='Train boundary')
axes[0].set_xlabel('Bit Length')
axes[0].set_ylabel('Macro-F1')
axes[0].set_title('Stopping Time — OOD Degradation')
axes[0].legend(fontsize=10)
axes[0].set_ylim(-0.02, max(st_f1s) * 1.3 + 0.02)

axes[1].plot(bl_list, ma_f1s, 's-', color='#DD8452', label='Max Altitude Resid.')
axes[1].axhline(y=0.1, color='gray', linestyle='--', alpha=0.5, label='Chance (10 classes)')
axes[1].axvline(x=24, color='red', linestyle=':', alpha=0.5, label='Train boundary')
axes[1].set_xlabel('Bit Length')
axes[1].set_ylabel('Macro-F1')
axes[1].set_title('Max Altitude — OOD Degradation')
axes[1].legend(fontsize=10)
axes[1].set_ylim(-0.02, max(ma_f1s) * 1.3 + 0.02)

plt.tight_layout()
fig.savefig(FIG_DIR / "ood_degradation_by_bl.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "ood_degradation_by_bl.png", bbox_inches='tight')
plt.close()

# Residual distribution shift
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(train_st_residual, bins=100, density=True, alpha=0.6, color='#4C72B0', label='Train (BL 1-24)')
axes[0].hist(ood_st_residual, bins=100, density=True, alpha=0.6, color='#DD8452', label='OOD (BL 24-40)')
axes[0].set_xlabel('Stopping Time Residual')
axes[0].set_ylabel('Density')
axes[0].set_title('Residual Distribution Shift')
axes[0].legend()

axes[1].hist(train_ma_residual, bins=100, density=True, alpha=0.6, color='#4C72B0', label='Train (BL 1-24)')
axes[1].hist(ood_ma_residual, bins=100, density=True, alpha=0.6, color='#DD8452', label='OOD (BL 24-40)')
axes[1].set_xlabel('Max Altitude Residual')
axes[1].set_ylabel('Density')
axes[1].set_title('Residual Distribution Shift')
axes[1].legend()

plt.tight_layout()
fig.savefig(FIG_DIR / "ood_residual_shift.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "ood_residual_shift.png", bbox_inches='tight')
plt.close()

print("  Saved plots", flush=True)

# ============================================================
# Save
# ============================================================
out_path = RESULTS_DIR / "ood_pilot.json"
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved results to {out_path}")

# Summary
print("\n" + "="*60)
print("OOD Pilot Summary")
print("="*60)
print(f"  Stopping Time Residual OOD F1: {macro_f1_st:.4f} (in-dist: 0.2079)")
print(f"  Max Altitude Residual OOD F1:  {macro_f1_ma:.4f} (in-dist: 0.7236)")
print(f"  Linear regression extrapolation:")
print(f"    ST: R²={r2_lin:.4f}, MAE={mae_lin:.1f}")
print(f"    MA: R²={r2_lin_ma:.4f}, MAE={mae_lin_ma:.1f}")
