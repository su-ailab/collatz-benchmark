#!/usr/bin/env python3
"""
Family Redundancy Test

Predict family_guarded labels from stopping_time + max_altitude_log2 alone.
If accuracy > 80%, families are just stopping time in a fake mustache.

Uses decision tree (fast with many classes) and nearest-centroid as two
independent checks. Subsamples to 500K for tractability.
"""

import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


FEATURES_PATH = Path("data/features_guarded.parquet")
RESULTS_PATH = Path("results/family_redundancy_test.json")
SUBSAMPLE = 500_000


def run_test(X, y, clf_class, clf_kwargs, name):
    """Train classifier on 80/20 stratified split."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    print(f"  Train: {len(X_tr):,}, Test: {len(X_te):,}, Features: {X.shape[1]}")

    t0 = time.time()
    clf = clf_class(**clf_kwargs)
    clf.fit(X_tr_s, y_tr)
    train_time = time.time() - t0

    y_pred = clf.predict(X_te_s)
    acc = accuracy_score(y_te, y_pred)
    macro_f1 = f1_score(y_te, y_pred, average='macro', zero_division=0)

    most_common = Counter(y_tr).most_common(1)[0]
    baseline_acc = float((y_te == most_common[0]).mean())

    print(f"  Accuracy:  {acc:.4f}  (majority baseline: {baseline_acc:.4f})")
    print(f"  Macro-F1:  {macro_f1:.4f}")
    print(f"  Time:      {train_time:.1f}s")

    return {
        'accuracy': round(float(acc), 4),
        'macro_f1': round(float(macro_f1), 4),
        'majority_baseline': round(float(baseline_acc), 4),
        'train_size': int(len(X_tr)),
        'test_size': int(len(X_te)),
        'n_features': int(X.shape[1]),
        'train_time_s': round(train_time, 1),
        'classifier': name,
    }


def main():
    print("Loading features...")
    t0 = time.time()
    df = pq.read_table(FEATURES_PATH,
                       columns=['n', 'stopping_time', 'max_altitude_log2',
                                'bit_length', 'family_guarded']
                       ).to_pandas()
    print(f"  {len(df):,} rows in {time.time() - t0:.1f}s\n")

    df = df[df['family_guarded'] != 0].copy()
    n_full = len(df)
    n_families = df['family_guarded'].nunique()
    print(f"  After removing 'Other': {n_full:,} rows, {n_families} families")

    # Stratified subsample
    if len(df) > SUBSAMPLE:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=SUBSAMPLE, random_state=42)
        idx, _ = next(sss.split(df, df['family_guarded']))
        df = df.iloc[idx]
        print(f"  Subsampled to {len(df):,} rows (preserving class proportions)")
    print()

    y = df['family_guarded'].values

    all_results = {}

    # ═══ Feature sets ═══
    feature_sets = {
        'stop_plus_alt': ['stopping_time', 'max_altitude_log2'],
        'stop_plus_alt_plus_bitlen': ['stopping_time', 'max_altitude_log2', 'bit_length'],
        'stop_only': ['stopping_time'],
    }

    # ═══ Classifiers ═══
    classifiers = {
        'decision_tree': (DecisionTreeClassifier, {'max_depth': 20, 'random_state': 42}),
        'nearest_centroid': (NearestCentroid, {}),
    }

    for feat_name, feat_cols in feature_sets.items():
        X = df[feat_cols].values.astype(np.float32)
        all_results[feat_name] = {}

        for clf_name, (clf_class, clf_kwargs) in classifiers.items():
            label = f"{feat_name} / {clf_name}"
            print(f"═══ {label} ═══")
            result = run_test(X, y, clf_class, clf_kwargs, clf_name)
            all_results[feat_name][clf_name] = result
            print()

    # ═══ Summary ═══
    print("=" * 70)
    print("REDUNDANCY TEST SUMMARY")
    print("=" * 70)
    print(f"{'Features':<30s} {'Classifier':<20s} {'Accuracy':>10s} {'Macro-F1':>10s}")
    print("-" * 70)
    for feat_name, clf_results in all_results.items():
        for clf_name, res in clf_results.items():
            print(f"{feat_name:<30s} {clf_name:<20s} "
                  f"{res['accuracy']:>10.4f} {res['macro_f1']:>10.4f}")

    # Primary test: best accuracy across classifiers for stop+alt
    primary_accs = [r['accuracy'] for r in all_results['stop_plus_alt'].values()]
    best_acc = max(primary_accs)

    threshold = 0.80
    passed = best_acc < threshold
    print(f"\n  Threshold: best accuracy < {threshold}")
    print(f"  Best accuracy (stop+alt): {best_acc:.4f}")
    if passed:
        print(f"  ✓ PASSED — families carry information beyond stopping time + altitude")
    else:
        print(f"  ✗ FAILED — families are redundant with stopping time + altitude")
        print(f"    Action needed: refine labels with merge-depth or v_2 signature")

    # ═══ Save ═══
    results = {
        'test_description': 'Predict family labels from orbit summary stats alone',
        'classifiers_used': ['decision_tree (depth=20)', 'nearest_centroid'],
        'threshold': threshold,
        'passed': bool(passed),
        'best_accuracy_stop_alt': round(best_acc, 4),
        'n_samples_full': int(n_full),
        'n_samples_used': int(len(df)),
        'n_families': int(n_families),
        'tests': all_results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {RESULTS_PATH}")


if __name__ == '__main__':
    main()
