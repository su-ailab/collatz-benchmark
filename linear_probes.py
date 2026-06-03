#!/usr/bin/env python3
"""
Linear probes on transformer embeddings.
Test what properties the representation encodes beyond trivial features.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, balanced_accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

RESULTS_DIR = Path("results/transformer")

print("Loading embeddings and features...", flush=True)

# Load pre-computed embeddings
emb_data = np.load(RESULTS_DIR / "embeddings_10k.npz")
embeddings = emb_data['embeddings']  # (10K, 128)
indices = emb_data['indices']

# Load features
features_df = pd.read_parquet("data/features_final.parquet")
sub_df = features_df.iloc[indices]

# Family mapping
with open("results/xgboost/family_label_mapping.json") as f:
    fam_map = json.load(f)
top_k_set = set(fam_map['top_k_families'])
label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
OTHER_ID = fam_map['other_id']

# Prepare probe targets
probes = {
    'mod_4': sub_df['mod_4'].values,
    'mod_8': sub_df['mod_8'].values,
    'mod_3': sub_df['mod_3'].values,
    'mod_9': sub_df['mod_9'].values,
    'trailing_zeros': np.clip(sub_df['trailing_zeros'].values, 0, 10),  # clip for classification
    'v2_3n_plus_1': np.clip(sub_df['v2_3n_plus_1'].values, 0, 10),
    'hamming_weight_bin': pd.qcut(sub_df['hamming_weight'].values, q=5, labels=False, duplicates='drop'),
    'bit_length_bin': pd.qcut(sub_df['bit_length'].values, q=5, labels=False, duplicates='drop'),
}

# Continuous probes (regression)
regression_probes = {
    'bit_length': sub_df['bit_length'].values.astype(float),
    'log2_n': sub_df['log2_n'].values.astype(float),
    'hamming_weight': sub_df['hamming_weight'].values.astype(float),
    'stopping_time': sub_df['stopping_time'].values.astype(float),
}

# Train/test split (80/20)
n = len(embeddings)
rng = np.random.RandomState(42)
perm = rng.permutation(n)
n_train = int(0.8 * n)
train_idx = perm[:n_train]
test_idx = perm[n_train:]

X_train = embeddings[train_idx]
X_test = embeddings[test_idx]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

results = {}

# ============================================================
# Classification probes
# ============================================================
print("\n=== Classification Probes ===", flush=True)
print(f"{'Property':<25} {'n_classes':>10} {'Macro-F1':>10} {'BalAcc':>10}", flush=True)
print("-" * 60, flush=True)

for name, labels in probes.items():
    y_train = labels[train_idx]
    y_test = labels[test_idx]
    n_classes = len(np.unique(y_train))

    clf = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    ba = balanced_accuracy_score(y_test, y_pred)

    # Chance level
    chance_f1 = 1.0 / n_classes

    results[name] = {
        'type': 'classification',
        'n_classes': int(n_classes),
        'macro_f1': round(float(f1), 4),
        'balanced_accuracy': round(float(ba), 4),
        'chance_f1': round(float(chance_f1), 4),
    }

    print(f"{name:<25} {n_classes:>10} {f1:>10.4f} {ba:>10.4f}  (chance={chance_f1:.3f})", flush=True)

# ============================================================
# Regression probes
# ============================================================
print("\n=== Regression Probes ===", flush=True)
print(f"{'Property':<25} {'R²':>10} {'MAE':>10}", flush=True)
print("-" * 50, flush=True)

for name, values in regression_probes.items():
    y_train = values[train_idx]
    y_test = values[test_idx]

    reg = Ridge(alpha=1.0)
    reg.fit(X_train_s, y_train)
    y_pred = reg.predict(X_test_s)

    r2 = r2_score(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))

    results[name] = {
        'type': 'regression',
        'r2': round(float(r2), 4),
        'mae': round(float(mae), 4),
    }

    print(f"{name:<25} {r2:>10.4f} {mae:>10.2f}", flush=True)

# ============================================================
# Save
# ============================================================
out_path = RESULTS_DIR / "linear_probes.json"
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out_path}", flush=True)

# Summary
print("\n=== Summary ===")
print("Properties well-encoded (F1 >> chance or R² > 0.5):")
for name, r in results.items():
    if r['type'] == 'classification' and r['macro_f1'] > 2 * r['chance_f1']:
        print(f"  {name}: F1={r['macro_f1']:.3f} ({r['macro_f1']/r['chance_f1']:.1f}x chance)")
    elif r['type'] == 'regression' and r['r2'] > 0.5:
        print(f"  {name}: R²={r['r2']:.3f}")
