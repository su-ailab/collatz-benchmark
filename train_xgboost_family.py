#!/usr/bin/env python3
"""
Train LightGBM for family_guarded target.
Uses top-K families + "Other" bucket to keep memory feasible.
3334-class multiclass OOMs even at 100K samples; top-K grouping solves this.
"""

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import lightgbm as lgb
from sklearn.metrics import f1_score, balanced_accuracy_score

RESULTS_DIR = Path("results/xgboost")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 100  # Keep top 100 families, merge rest into "Other"

FEATURE_COLS = [
    'bit_length', 'log2_n', 'hamming_weight', 'trailing_zeros',
    'longest_run_ones', 'mod_4', 'mod_8', 'mod_16', 'mod_32',
    'mod_3', 'mod_9', 'mod_27', 'v2_3n_plus_1',
]

print("Loading data...", flush=True)
df = pd.read_parquet("data/features_final.parquet")
ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")

X_all = df[FEATURE_COLS].values.astype(np.float32)
y_raw = df['family_guarded'].values

# Identify top-K families by count
vc = pd.Series(y_raw).value_counts()
top_k_labels = set(vc.index[:TOP_K])
print(f"Top {TOP_K} families cover {vc.iloc[:TOP_K].sum():,}/{len(df):,} "
      f"= {vc.iloc[:TOP_K].sum()/len(df):.1%} of data")

# Remap: top-K families get IDs 0..K-1, everything else gets K ("Other")
top_k_sorted = sorted(top_k_labels)
label_map = {old: i for i, old in enumerate(top_k_sorted)}
OTHER_ID = TOP_K
y_all = np.array([label_map.get(v, OTHER_ID) for v in y_raw], dtype=np.int32)
num_class = TOP_K + 1  # top K + Other
inverse_map = {i: old for old, i in label_map.items()}
inverse_map[OTHER_ID] = -1  # "Other"

print(f"Mapped to {num_class} classes (top {TOP_K} + Other)")

# Load splits
splits = {}
for name in ['random', 'bitlength', 'residue']:
    d = np.load(f"data/splits/{name}.npz")
    splits[name] = {k: d[k] for k in d.files}

X_ood = ood[FEATURE_COLS].values.astype(np.float32)

lgb_params = {
    'objective': 'multiclass',
    'num_class': num_class,
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 50,
    'random_state': 42,
    'verbose': -1,
    'num_threads': 4,
}

results = {}

for split_name in ['random', 'bitlength', 'residue']:
    print(f"\n  Split: {split_name}", flush=True)
    train_idx = splits[split_name]['train']
    val_idx = splits[split_name]['val']
    test_idx = splits[split_name]['test']

    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    X_val = X_all[val_idx]
    y_val = y_all[val_idx]
    X_test = X_all[test_idx]
    y_test = y_all[test_idx]

    # Subsample large training sets
    if len(X_train) > 500_000:
        rng = np.random.RandomState(42)
        sub_idx = rng.choice(len(X_train), 500_000, replace=False)
        X_train = X_train[sub_idx]
        y_train = y_train[sub_idx]
        print(f"    Subsampled to {len(X_train):,}", flush=True)

    print(f"    Training LightGBM (n_train={len(X_train):,}, n_classes={num_class})...", flush=True)
    t0 = time.time()

    clf = lgb.LGBMClassifier(**lgb_params)
    clf.fit(X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.log_evaluation(0)])

    train_time = time.time() - t0
    print(f"    Training time: {train_time:.1f}s", flush=True)

    # Evaluate
    y_pred = clf.predict(X_test)

    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    y_val_pred = clf.predict(X_val)
    val_f1 = f1_score(y_val, y_val_pred, average='macro', zero_division=0)

    print(f"    Val Macro-F1:  {val_f1:.4f}", flush=True)
    print(f"    Test Macro-F1: {macro_f1:.4f}, Balanced Acc: {bal_acc:.4f}", flush=True)

    # Feature importance
    imp = clf.feature_importances_
    fi = sorted(zip(FEATURE_COLS, [float(v) for v in imp]), key=lambda x: -x[1])
    top3 = fi[:3]
    norm = sum(v for _, v in fi)
    fi_norm = [(k, round(v/norm, 3)) for k, v in fi]
    print(f"    Top 3 features: {fi_norm[0][0]}={fi_norm[0][1]:.3f}, "
          f"{fi_norm[1][0]}={fi_norm[1][1]:.3f}, {fi_norm[2][0]}={fi_norm[2][1]:.3f}")

    results[split_name] = {
        'macro_f1': round(float(macro_f1), 4),
        'balanced_accuracy': round(float(bal_acc), 4),
        'val_macro_f1': round(float(val_f1), 4),
        'n_train': int(len(X_train)),
        'n_test': int(len(X_test)),
        'n_classes': num_class,
        'top_k': TOP_K,
        'train_time_s': round(train_time, 1),
        'feature_importance_normalized': fi_norm[:5],
        'engine': 'lightgbm',
    }

    # Save model
    clf.booster_.save_model(str(RESULTS_DIR / f"model_family_{split_name}.json"))

# OOD evaluation
print("\n  OOD evaluation...", flush=True)
clf_ood = lgb.Booster(model_file=str(RESULTS_DIR / "model_family_random.json"))
y_ood_raw = ood['coalescence_anchor'].values
y_ood = np.array([label_map.get(v, OTHER_ID) for v in y_ood_raw], dtype=np.int32)

probs = clf_ood.predict(X_ood)
y_pred_ood = np.argmax(probs, axis=1).astype(np.int32)

macro_f1 = f1_score(y_ood, y_pred_ood, average='macro', zero_division=0)
bal_acc = balanced_accuracy_score(y_ood, y_pred_ood)
print(f"    OOD Macro-F1: {macro_f1:.4f}, Balanced Acc: {bal_acc:.4f}")

# Also report excluding "Other" class
non_other_mask = y_ood != OTHER_ID
if non_other_mask.sum() > 0:
    f1_no_other = f1_score(y_ood[non_other_mask], y_pred_ood[non_other_mask],
                           average='macro', zero_division=0)
    ba_no_other = balanced_accuracy_score(y_ood[non_other_mask], y_pred_ood[non_other_mask])
    print(f"    OOD (excl. Other): F1={f1_no_other:.4f}, BalAcc={ba_no_other:.4f} "
          f"(n={non_other_mask.sum():,})")
else:
    f1_no_other = 0.0
    ba_no_other = 0.0

results['ood'] = {
    'macro_f1': round(float(macro_f1), 4),
    'balanced_accuracy': round(float(bal_acc), 4),
    'macro_f1_excl_other': round(float(f1_no_other), 4),
    'balanced_accuracy_excl_other': round(float(ba_no_other), 4),
    'n_test': int(len(y_ood)),
    'n_known_families': int(non_other_mask.sum()),
}

# Save
out_path = RESULTS_DIR / "family_results.json"
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out_path}")

# Also save the label mapping for reproducibility
mapping_path = RESULTS_DIR / "family_label_mapping.json"
with open(mapping_path, 'w') as f:
    json.dump({
        'top_k': TOP_K,
        'num_class': num_class,
        'top_k_families': top_k_sorted,
        'other_id': OTHER_ID,
    }, f, indent=2)
print(f"Saved label mapping to {mapping_path}")

# Summary
print("\n" + "="*60)
print(f"Family Label Results — Top {TOP_K} + Other (Macro-F1)")
print("="*60)
for split in ['random', 'bitlength', 'residue', 'ood']:
    r = results[split]
    print(f"  {split:<15} F1={r['macro_f1']:.4f}  BalAcc={r['balanced_accuracy']:.4f}")
