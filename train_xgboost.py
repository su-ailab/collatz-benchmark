#!/usr/bin/env python3
"""
XGBoost Training

Train XGBoost on full arithmetic feature vector for three targets:
  1. Stopping time residual decile
  2. Max altitude residual decile
  3. Family label (guarded)

Evaluate on all four splits: random, bit-length holdout, residue holdout, OOD.
"""

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import xgboost as xgb
from sklearn.metrics import f1_score, balanced_accuracy_score

RESULTS_DIR = Path("results/xgboost")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Feature columns ──
FEATURE_COLS = [
    'bit_length', 'log2_n', 'hamming_weight', 'trailing_zeros',
    'longest_run_ones', 'mod_4', 'mod_8', 'mod_16', 'mod_32',
    'mod_3', 'mod_9', 'mod_27', 'v2_3n_plus_1',
]

TARGETS = [
    ('stopping_time_residual_decile', 'stop_res_decile', 10),
    ('max_altitude_log2_residual_decile', 'max_alt_res_decile', 10),
    ('family_guarded', 'family', None),  # num_class determined at runtime
]

SPLIT_NAMES = ['random', 'bitlength', 'residue']

print("Loading data...", flush=True)
df = pd.read_parquet("data/features_final.parquet")
ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")

X_all = df[FEATURE_COLS].values.astype(np.float32)

# Load splits
splits = {}
for name in SPLIT_NAMES:
    d = np.load(f"data/splits/{name}.npz")
    splits[name] = {k: d[k] for k in d.files}

# Load residual target info for OOD label computation
res_info = json.load(open("results/residual_targets.json"))

# Prepare OOD features
X_ood = ood[FEATURE_COLS].values.astype(np.float32)


def compute_ood_labels(target_col):
    """Compute OOD labels for residual targets using training-set boundaries."""
    if target_col == 'family_guarded':
        return ood['coalescence_anchor'].values
    elif target_col == 'stopping_time_residual_decile':
        boundaries = res_info['stopping_time_deciles']['boundaries']
        poly2 = res_info['stopping_time_regression']['poly2']
        coeffs = poly2['coefficients'] + [poly2['intercept']]
        bl_ood = ood['bit_length'].values.astype(np.float64)
        st_ood = ood['stopping_time'].values.astype(np.float64)
        expected = np.polyval(coeffs, bl_ood)
        residual = st_ood - expected
        y = np.digitize(residual, boundaries) - 1
        return np.clip(y, 0, 9).astype(np.int8)
    elif target_col == 'max_altitude_log2_residual_decile':
        boundaries = res_info['max_altitude_log2_deciles']['boundaries']
        poly2 = res_info['max_altitude_log2_regression']['poly2']
        coeffs = poly2['coefficients'] + [poly2['intercept']]
        bl_ood = ood['bit_length'].values.astype(np.float64)
        ma_ood = ood['max_altitude_log2'].values.astype(np.float64)
        expected = np.polyval(coeffs, bl_ood)
        residual = ma_ood - expected
        y = np.digitize(residual, boundaries) - 1
        return np.clip(y, 0, 9).astype(np.int8)


def train_and_eval(target_col, target_short, num_class):
    """Train XGBoost for one target, evaluate on all splits."""
    print(f"\n{'='*60}", flush=True)
    print(f"Target: {target_col}", flush=True)
    print(f"{'='*60}", flush=True)

    y_all = df[target_col].values

    # For family labels, remap to contiguous 0..K-1
    if target_col == 'family_guarded':
        unique_labels = np.unique(y_all)
        label_map = {old: new for new, old in enumerate(unique_labels)}
        y_all_mapped = np.array([label_map[v] for v in y_all], dtype=np.int32)
        num_class = len(unique_labels)
        inverse_map = {v: k for k, v in label_map.items()}
    else:
        y_all_mapped = y_all.astype(np.int32)
        if num_class is None:
            num_class = int(y_all_mapped.max()) + 1
        label_map = None
        inverse_map = None

    results = {}

    for split_name in SPLIT_NAMES:
        print(f"\n  Split: {split_name}", flush=True)
        train_idx = splits[split_name]['train']
        val_idx = splits[split_name]['val']
        test_idx = splits[split_name]['test']

        X_train = X_all[train_idx]
        y_train = y_all_mapped[train_idx]
        X_val = X_all[val_idx]
        y_val = y_all_mapped[val_idx]
        X_test = X_all[test_idx]
        y_test = y_all_mapped[test_idx]

        # XGBoost params
        params = {
            'objective': 'multi:softmax',
            'num_class': num_class,
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 300,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 5,
            'tree_method': 'hist',
            'device': 'cuda',
            'random_state': 42,
            'verbosity': 0,
        }

        # For family (3334 classes), XGBoost OOMs — use LightGBM instead
        if target_col == 'family_guarded':
            params = None  # signal to use LightGBM path below

        use_lgbm = (params is None)

        if use_lgbm:
            import lightgbm as lgb
            lgb_params = {
                'objective': 'multiclass',
                'num_class': num_class,
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 200,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_samples': 50,
                'random_state': 42,
                'verbose': -1,
                'num_threads': -1,
                'device_type': 'cpu',
            }
            # Subsample for large training sets — 3334 classes is expensive
            if len(X_train) > 1_000_000:
                rng_sub = np.random.RandomState(42)
                sub_idx = rng_sub.choice(len(X_train), 1_000_000, replace=False)
                X_train = X_train[sub_idx]
                y_train = y_train[sub_idx]
                print(f"    Subsampled to {len(X_train):,}", flush=True)

            print(f"    Training LightGBM (n_train={len(X_train):,}, "
                  f"n_classes={num_class})...", flush=True)
            t0 = time.time()
            clf = lgb.LGBMClassifier(**lgb_params)
            clf.fit(X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.log_evaluation(0)])
            actual_params = lgb_params
        else:
            print(f"    Training XGBoost (n_train={len(X_train):,}, "
                  f"n_classes={num_class})...", flush=True)
            t0 = time.time()
            clf = xgb.XGBClassifier(**params)
            clf.fit(X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False)
            actual_params = params

        train_time = time.time() - t0
        print(f"    Training time: {train_time:.1f}s", flush=True)

        # Evaluate on test
        y_pred = clf.predict(X_test)

        # Map back to original labels for family
        if label_map is not None:
            y_test_orig = np.array([inverse_map[v] for v in y_test])
            y_pred_orig = np.array([inverse_map.get(v, -999) for v in y_pred])
        else:
            y_test_orig = y_test
            y_pred_orig = y_pred

        macro_f1 = f1_score(y_test_orig, y_pred_orig, average='macro', zero_division=0)
        bal_acc = balanced_accuracy_score(y_test_orig, y_pred_orig)

        # Also get val metrics
        y_val_pred = clf.predict(X_val)
        if label_map is not None:
            y_val_orig = np.array([inverse_map[v] for v in y_val])
            y_val_pred_orig = np.array([inverse_map.get(v, -999) for v in y_val_pred])
        else:
            y_val_orig = y_val
            y_val_pred_orig = y_val_pred
        val_f1 = f1_score(y_val_orig, y_val_pred_orig, average='macro', zero_division=0)

        print(f"    Val Macro-F1:  {val_f1:.4f}", flush=True)
        print(f"    Test Macro-F1: {macro_f1:.4f}, Balanced Acc: {bal_acc:.4f}", flush=True)

        results[split_name] = {
            'macro_f1': round(float(macro_f1), 4),
            'balanced_accuracy': round(float(bal_acc), 4),
            'val_macro_f1': round(float(val_f1), 4),
            'n_train': int(len(X_train)),
            'n_test': int(len(X_test)),
            'train_time_s': round(train_time, 1),
            'params': {k: str(v) for k, v in actual_params.items()},
            'engine': 'lightgbm' if use_lgbm else 'xgboost',
        }

        # Feature importance
        imp = clf.feature_importances_
        fi = sorted(zip(FEATURE_COLS, imp.tolist()), key=lambda x: -x[1])
        results[split_name]['feature_importance'] = fi[:5]
        print(f"    Top 3 features: {fi[0][0]}={fi[0][1]:.3f}, "
              f"{fi[1][0]}={fi[1][1]:.3f}, {fi[2][0]}={fi[2][1]:.3f}")

        # Save model for later SHAP
        model_path = RESULTS_DIR / f"model_{target_short}_{split_name}.json"
        if use_lgbm:
            clf.booster_.save_model(str(model_path))
        else:
            clf.save_model(str(model_path))

    # ── OOD evaluation ──
    print(f"\n  OOD evaluation...", flush=True)
    # Use random split's model for OOD — reuse clf from last split (random was first)
    # Re-load from saved model
    model_path = RESULTS_DIR / f"model_{target_short}_random.json"
    if target_col == 'family_guarded':
        import lightgbm as lgb
        clf_ood = lgb.Booster(model_file=str(model_path))
    else:
        clf_ood = xgb.XGBClassifier()
        clf_ood.load_model(str(model_path))

    y_ood = compute_ood_labels(target_col)

    # For family, we need to map OOD labels
    if label_map is not None:
        # OOD may have anchors not in training set
        y_ood_mapped = np.array([label_map.get(v, -1) for v in y_ood])
        valid_mask = y_ood_mapped >= 0
        print(f"    OOD: {valid_mask.sum():,}/{len(y_ood):,} have known family labels")
        if valid_mask.sum() > 0:
            # LightGBM Booster returns probabilities
            probs = clf_ood.predict(X_ood[valid_mask])
            y_pred_ood = np.argmax(probs, axis=1)
            y_pred_orig = np.array([inverse_map.get(int(v), -999) for v in y_pred_ood])
            y_test_orig = np.array([inverse_map.get(int(v), -999) for v in y_ood_mapped[valid_mask]])
            macro_f1 = f1_score(y_test_orig, y_pred_orig, average='macro', zero_division=0)
            bal_acc = balanced_accuracy_score(y_test_orig, y_pred_orig)
        else:
            macro_f1 = 0.0
            bal_acc = 0.0
    else:
        y_pred_ood = clf_ood.predict(X_ood)
        macro_f1 = f1_score(y_ood, y_pred_ood, average='macro', zero_division=0)
        bal_acc = balanced_accuracy_score(y_ood, y_pred_ood)

    print(f"    OOD Macro-F1: {macro_f1:.4f}, Balanced Acc: {bal_acc:.4f}")

    # Check decile distribution for OOD residuals
    if target_col != 'family_guarded':
        ood_decile_dist = Counter(y_ood.tolist())
        n_unique_deciles = len(ood_decile_dist)
        print(f"    OOD decile distribution: {n_unique_deciles} unique deciles")
        if n_unique_deciles <= 2:
            print(f"    WARNING: OOD residual labels are degenerate "
                  f"(poly2 extrapolation issue)")

    results['ood'] = {
        'macro_f1': round(float(macro_f1), 4),
        'balanced_accuracy': round(float(bal_acc), 4),
        'n_test': int(len(X_ood)) if label_map is None else int(valid_mask.sum()),
    }

    return results


# ── Run all targets ──
all_results = {}
for target_col, target_short, num_class in TARGETS:
    all_results[target_col] = train_and_eval(target_col, target_short, num_class)

# ── Save ──
out = {
    'model': 'xgboost',
    'features': FEATURE_COLS,
    'targets': all_results,
}
out_path = RESULTS_DIR / "xgboost_results.json"
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved to {out_path}")

# ── Summary table ──
print("\n" + "="*80)
print("SUMMARY: XGBoost Results (Macro-F1)")
print("="*80)
print(f"{'Target':<40} {'Random':>10} {'BL Hold':>10} {'Residue':>10} {'OOD':>10}")
print("-"*80)
for target_col, target_short, _ in TARGETS:
    r = all_results[target_col]
    print(f"{target_col:<40} "
          f"{r['random']['macro_f1']:>10.4f} "
          f"{r['bitlength']['macro_f1']:>10.4f} "
          f"{r['residue']['macro_f1']:>10.4f} "
          f"{r['ood']['macro_f1']:>10.4f}")
print("-"*80)

# ── Comparison with baseline ──
baseline = json.load(open("results/bitlength_baseline.json"))
print("\nGap over bit-length baseline (Macro-F1):")
print(f"{'Target':<40} {'Random':>10} {'BL Hold':>10} {'Residue':>10}")
print("-"*70)
for target_col, _, _ in TARGETS:
    r = all_results[target_col]
    b = baseline['targets'][target_col]
    for split in ['random', 'bitlength', 'residue']:
        gap = r[split]['macro_f1'] - b[split]['macro_f1']
    print(f"{target_col:<40} "
          f"{r['random']['macro_f1'] - b['random']['macro_f1']:>+10.4f} "
          f"{r['bitlength']['macro_f1'] - b['bitlength']['macro_f1']:>+10.4f} "
          f"{r['residue']['macro_f1'] - b['residue']['macro_f1']:>+10.4f}")
print("-"*70)
print("(Checkpoint: gap must be > 5 pts = 0.05 on residual targets)")
