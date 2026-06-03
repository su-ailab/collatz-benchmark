#!/usr/bin/env python3
"""
SHAP analysis on XGBoost/LightGBM models.
Uses TreeExplainer for efficient SHAP values on tree-based models.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
import lightgbm as lgb

RESULTS_DIR = Path("results/xgboost")
FIG_DIR = Path("figures/shap")
FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    'bit_length', 'log2_n', 'hamming_weight', 'trailing_zeros',
    'longest_run_ones', 'mod_4', 'mod_8', 'mod_16', 'mod_32',
    'mod_3', 'mod_9', 'mod_27', 'v2_3n_plus_1',
]

# Shorter display names
DISPLAY_NAMES = {
    'bit_length': 'bit_length',
    'log2_n': 'log₂(n)',
    'hamming_weight': 'hamming_wt',
    'trailing_zeros': 'trailing_0s',
    'longest_run_ones': 'longest_1s',
    'mod_4': 'mod 4',
    'mod_8': 'mod 8',
    'mod_16': 'mod 16',
    'mod_32': 'mod 32',
    'mod_3': 'mod 3',
    'mod_9': 'mod 9',
    'mod_27': 'mod 27',
    'v2_3n_plus_1': 'v₂(3n+1)',
}

print("Loading data...", flush=True)
df = pd.read_parquet("data/features_final.parquet")

# Use a subsample for SHAP (10K is standard for TreeExplainer)
rng = np.random.RandomState(42)
shap_idx = rng.choice(len(df), 10_000, replace=False)
X_shap = df.iloc[shap_idx][FEATURE_COLS].copy()
X_shap.columns = [DISPLAY_NAMES.get(c, c) for c in X_shap.columns]

# Matplotlib settings per CLAUDE.md
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 150,
})

shap_results = {}

# ============================================================
# 1. Stopping Time Residual Decile
# ============================================================
print("\n=== Stopping Time Residual Decile ===", flush=True)
model_path = RESULTS_DIR / "model_stop_res_decile_random.json"
booster = xgb.Booster()
booster.load_model(str(model_path))

explainer = shap.TreeExplainer(booster)
X_shap_arr = X_shap.values.astype(np.float32)
shap_values = explainer.shap_values(X_shap_arr)
print(f"  SHAP values shape: {np.array(shap_values).shape}", flush=True)

# For multiclass, shap_values is list of arrays (one per class) or 3D array
if isinstance(shap_values, list):
    # Average absolute SHAP across classes
    shap_abs_mean = np.mean([np.abs(sv) for sv in shap_values], axis=0)
else:
    if shap_values.ndim == 3:
        shap_abs_mean = np.mean(np.abs(shap_values), axis=2)
    else:
        shap_abs_mean = np.abs(shap_values)

# Global feature importance
global_imp = shap_abs_mean.mean(axis=0)
feature_order = np.argsort(global_imp)[::-1]

# Bar plot
fig, ax = plt.subplots(figsize=(8, 5))
feat_names = list(X_shap.columns)
sorted_names = [feat_names[i] for i in feature_order]
sorted_imp = global_imp[feature_order]
ax.barh(range(len(sorted_names)), sorted_imp[::-1], color='#4C72B0')
ax.set_yticks(range(len(sorted_names)))
ax.set_yticklabels(sorted_names[::-1])
ax.set_xlabel('Mean |SHAP value|')
ax.set_title('Stopping Time Residual — Feature Importance')
plt.tight_layout()
fig.savefig(FIG_DIR / "shap_stopping_time_bar.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "shap_stopping_time_bar.png", bbox_inches='tight')
plt.close()
print("  Saved bar plot", flush=True)

# Beeswarm for the first class or overall
# Use class 0's SHAP values for beeswarm
if isinstance(shap_values, list):
    sv_for_plot = shap_values[0]
else:
    sv_for_plot = shap_values[:, :, 0] if shap_values.ndim == 3 else shap_values

fig, ax = plt.subplots(figsize=(8, 5))
shap.summary_plot(sv_for_plot, X_shap, plot_type="dot", show=False, max_display=13)
plt.title('Stopping Time Residual — SHAP Summary (class 0)')
plt.tight_layout()
plt.savefig(FIG_DIR / "shap_stopping_time_beeswarm.pdf", bbox_inches='tight')
plt.savefig(FIG_DIR / "shap_stopping_time_beeswarm.png", bbox_inches='tight')
plt.close()
print("  Saved beeswarm plot", flush=True)

shap_results['stopping_time_residual'] = {
    'feature_importance': {feat_names[i]: round(float(global_imp[i]), 6) for i in range(len(feat_names))},
    'top_5': [(sorted_names[i], round(float(sorted_imp[i]), 6)) for i in range(5)],
}

# ============================================================
# 2. Max Altitude Residual Decile
# ============================================================
print("\n=== Max Altitude Residual Decile ===", flush=True)
model_path = RESULTS_DIR / "model_max_alt_res_decile_random.json"
booster2 = xgb.Booster()
booster2.load_model(str(model_path))

explainer2 = shap.TreeExplainer(booster2)
shap_values2 = explainer2.shap_values(X_shap_arr)
print(f"  SHAP values shape: {np.array(shap_values2).shape}", flush=True)

if isinstance(shap_values2, list):
    shap_abs_mean2 = np.mean([np.abs(sv) for sv in shap_values2], axis=0)
else:
    if shap_values2.ndim == 3:
        shap_abs_mean2 = np.mean(np.abs(shap_values2), axis=2)
    else:
        shap_abs_mean2 = np.abs(shap_values2)

global_imp2 = shap_abs_mean2.mean(axis=0)
feature_order2 = np.argsort(global_imp2)[::-1]

fig, ax = plt.subplots(figsize=(8, 5))
sorted_names2 = [feat_names[i] for i in feature_order2]
sorted_imp2 = global_imp2[feature_order2]
ax.barh(range(len(sorted_names2)), sorted_imp2[::-1], color='#DD8452')
ax.set_yticks(range(len(sorted_names2)))
ax.set_yticklabels(sorted_names2[::-1])
ax.set_xlabel('Mean |SHAP value|')
ax.set_title('Max Altitude Residual — Feature Importance')
plt.tight_layout()
fig.savefig(FIG_DIR / "shap_max_altitude_bar.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "shap_max_altitude_bar.png", bbox_inches='tight')
plt.close()
print("  Saved bar plot", flush=True)

if isinstance(shap_values2, list):
    sv_for_plot2 = shap_values2[0]
else:
    sv_for_plot2 = shap_values2[:, :, 0] if shap_values2.ndim == 3 else shap_values2

fig, ax = plt.subplots(figsize=(8, 5))
shap.summary_plot(sv_for_plot2, X_shap, plot_type="dot", show=False, max_display=13)
plt.title('Max Altitude Residual — SHAP Summary (class 0)')
plt.tight_layout()
plt.savefig(FIG_DIR / "shap_max_altitude_beeswarm.pdf", bbox_inches='tight')
plt.savefig(FIG_DIR / "shap_max_altitude_beeswarm.png", bbox_inches='tight')
plt.close()
print("  Saved beeswarm plot", flush=True)

shap_results['max_altitude_residual'] = {
    'feature_importance': {feat_names[i]: round(float(global_imp2[i]), 6) for i in range(len(feat_names))},
    'top_5': [(sorted_names2[i], round(float(sorted_imp2[i]), 6)) for i in range(5)],
}

# ============================================================
# 3. SHAP Interaction (top pair for max altitude — strongest model)
# ============================================================
print("\n=== SHAP Interaction Effects (Max Altitude) ===", flush=True)
# Use a smaller sample for interactions (expensive)
X_interact = X_shap_arr[:2000]
try:
    shap_interaction = explainer2.shap_interaction_values(X_interact)
    if isinstance(shap_interaction, list):
        # Average across classes
        interact_avg = np.mean([np.abs(si) for si in shap_interaction], axis=0)
    else:
        if shap_interaction.ndim == 4:
            interact_avg = np.mean(np.abs(shap_interaction), axis=3)
        else:
            interact_avg = np.abs(shap_interaction)

    # Average over samples
    interact_mean = interact_avg.mean(axis=0)
    # Zero diagonal (main effects)
    np.fill_diagonal(interact_mean, 0)

    # Top interactions
    top_pairs = []
    for i in range(len(feat_names)):
        for j in range(i+1, len(feat_names)):
            top_pairs.append((feat_names[i], feat_names[j], float(interact_mean[i, j])))
    top_pairs.sort(key=lambda x: -x[2])

    print("  Top 5 interactions:")
    for f1, f2, val in top_pairs[:5]:
        print(f"    {f1} x {f2}: {val:.6f}")

    shap_results['interactions_max_altitude'] = {
        'top_5': [(f1, f2, round(v, 6)) for f1, f2, v in top_pairs[:5]]
    }

    # Interaction heatmap
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(interact_mean, cmap='YlOrRd')
    ax.set_xticks(range(len(feat_names)))
    ax.set_xticklabels(feat_names, rotation=45, ha='right', fontsize=10)
    ax.set_yticks(range(len(feat_names)))
    ax.set_yticklabels(feat_names, fontsize=10)
    ax.set_title('Max Altitude — SHAP Interaction Heatmap')
    plt.colorbar(im, ax=ax, label='Mean |SHAP interaction|')
    plt.tight_layout()
    fig.savefig(FIG_DIR / "shap_interaction_heatmap.pdf", bbox_inches='tight')
    fig.savefig(FIG_DIR / "shap_interaction_heatmap.png", bbox_inches='tight')
    plt.close()
    print("  Saved interaction heatmap", flush=True)

except Exception as e:
    print(f"  Interaction values failed: {e}")
    shap_results['interactions_max_altitude'] = {'error': str(e)}

# ============================================================
# Save results
# ============================================================
out_path = RESULTS_DIR / "shap_results.json"
with open(out_path, 'w') as f:
    json.dump(shap_results, f, indent=2)
print(f"\nSaved results to {out_path}")
print(f"Figures saved to {FIG_DIR}/")
print("Done.", flush=True)
