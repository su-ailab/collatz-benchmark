#!/usr/bin/env python3
"""
Create All Splits

Four split types:
1. Random 80/10/10
2. Bit-length holdout: train ≤20 bits, test 21-23 bits
3. Residue holdout: hold out selected residue classes mod 16
4. Large-number OOD: pre-registered stratified sample from 10^7-10^12
   (scheme only — actual generation in design_ood_sample.py)

Saves split indices to data/splits/.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FEATURES_PATH = Path("data/features_final.parquet")
SPLITS_DIR = Path("data/splits")
RESULTS_PATH = Path("results/splits.json")
SEED = 42


def verify_no_overlap(train, val, test, name):
    """Verify train/val/test have no overlap."""
    t_v = np.intersect1d(train, val)
    t_t = np.intersect1d(train, test)
    v_t = np.intersect1d(val, test)
    assert len(t_v) == 0 and len(t_t) == 0 and len(v_t) == 0, \
        f"{name}: overlap detected! t∩v={len(t_v)}, t∩t={len(t_t)}, v∩t={len(v_t)}"


def split_summary(df, train_idx, val_idx, test_idx, name):
    """Print and return summary statistics for a split."""
    total = len(train_idx) + len(val_idx) + len(test_idx)
    print(f"\n  {name}:")
    print(f"    Train: {len(train_idx):>10,} ({len(train_idx)/total*100:.1f}%)")
    print(f"    Val:   {len(val_idx):>10,} ({len(val_idx)/total*100:.1f}%)")
    print(f"    Test:  {len(test_idx):>10,} ({len(test_idx)/total*100:.1f}%)")

    # Bit-length distribution per split
    for split_name, idx in [('train', train_idx), ('val', val_idx), ('test', test_idx)]:
        bl = df.iloc[idx]['bit_length']
        print(f"    {split_name} bit-length: [{bl.min()}, {bl.max()}], "
              f"mean={bl.mean():.1f}")

    # Family coverage
    train_families = set(df.iloc[train_idx]['family_guarded'].unique())
    test_families = set(df.iloc[test_idx]['family_guarded'].unique())
    shared = train_families & test_families
    test_only = test_families - train_families
    print(f"    Family coverage: train={len(train_families)}, test={len(test_families)}, "
          f"shared={len(shared)}, test-only={len(test_only)}")

    return {
        'train_size': len(train_idx),
        'val_size': len(val_idx),
        'test_size': len(test_idx),
        'train_bl_range': [int(df.iloc[train_idx]['bit_length'].min()),
                           int(df.iloc[train_idx]['bit_length'].max())],
        'test_bl_range': [int(df.iloc[test_idx]['bit_length'].min()),
                          int(df.iloc[test_idx]['bit_length'].max())],
        'train_families': len(train_families),
        'test_families': len(test_families),
        'shared_families': len(shared),
        'test_only_families': len(test_only),
    }


def main():
    print("Loading features...")
    t0 = time.time()
    df = pq.read_table(FEATURES_PATH,
                       columns=['n', 'bit_length', 'family_guarded',
                                'mod_16', 'stopping_time_residual_decile']
                       ).to_pandas()
    N = len(df)
    print(f"  {N:,} rows in {time.time() - t0:.1f}s\n")

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # ═══ Split 1: Random 80/10/10 ═══
    print("═══ Split 1: Random 80/10/10 ═══")
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(N)
    n_train = int(N * 0.8)
    n_val = int(N * 0.1)

    train_idx = np.sort(perm[:n_train])
    val_idx = np.sort(perm[n_train:n_train + n_val])
    test_idx = np.sort(perm[n_train + n_val:])

    verify_no_overlap(train_idx, val_idx, test_idx, "random")
    results['random'] = split_summary(df, train_idx, val_idx, test_idx, "Random")

    np.savez_compressed(SPLITS_DIR / 'random.npz',
                        train=train_idx, val=val_idx, test=test_idx)

    # ═══ Split 2: Bit-length holdout ═══
    # Train: ≤20 bits, Val: random 10% of train, Test: 21-23 bits
    print("\n═══ Split 2: Bit-length holdout (train ≤20, test 21-23) ═══")
    bl = df['bit_length'].values

    train_pool = np.where(bl <= 20)[0]
    test_idx_bl = np.where((bl >= 21) & (bl <= 23))[0]

    # Split train_pool into train (90%) and val (10%)
    rng2 = np.random.RandomState(SEED)
    perm2 = rng2.permutation(len(train_pool))
    n_val_bl = int(len(train_pool) * 0.1)
    val_idx_bl = np.sort(train_pool[perm2[:n_val_bl]])
    train_idx_bl = np.sort(train_pool[perm2[n_val_bl:]])

    verify_no_overlap(train_idx_bl, val_idx_bl, test_idx_bl, "bitlength")
    results['bitlength'] = split_summary(df, train_idx_bl, val_idx_bl, test_idx_bl,
                                         "Bit-length holdout")

    # Per-bit-length counts in test
    print("    Test set bit-length breakdown:")
    for b in [21, 22, 23]:
        count = (bl[test_idx_bl] == b).sum()
        print(f"      bl={b}: {count:,}")

    np.savez_compressed(SPLITS_DIR / 'bitlength.npz',
                        train=train_idx_bl, val=val_idx_bl, test=test_idx_bl)

    # ═══ Split 3: Residue holdout ═══
    # Hold out n ≡ {3, 7, 11, 15} mod 16 (the ≡3 mod 4 residue classes)
    print("\n═══ Split 3: Residue holdout (hold out n ≡ {3,7,11,15} mod 16) ═══")
    mod16 = df['mod_16'].values
    holdout_residues = {3, 7, 11, 15}

    is_holdout = np.isin(mod16, list(holdout_residues))
    train_pool_res = np.where(~is_holdout)[0]
    test_idx_res = np.where(is_holdout)[0]

    # Split train_pool into train (90%) and val (10%)
    rng3 = np.random.RandomState(SEED)
    perm3 = rng3.permutation(len(train_pool_res))
    n_val_res = int(len(train_pool_res) * 0.1)
    val_idx_res = np.sort(train_pool_res[perm3[:n_val_res]])
    train_idx_res = np.sort(train_pool_res[perm3[n_val_res:]])

    verify_no_overlap(train_idx_res, val_idx_res, test_idx_res, "residue")
    results['residue'] = split_summary(df, train_idx_res, val_idx_res, test_idx_res,
                                       "Residue holdout")

    print(f"    Holdout residues mod 16: {sorted(holdout_residues)}")
    print(f"    Train residues mod 16: {sorted(set(range(16)) - holdout_residues)}")

    np.savez_compressed(SPLITS_DIR / 'residue.npz',
                        train=train_idx_res, val=val_idx_res, test=test_idx_res)

    # ═══ Split 4: Large-number OOD (placeholder) ═══
    # Actual OOD samples generated in design_ood_sample.py
    # Here we just record the scheme
    print("\n═══ Split 4: Large-number OOD ═══")
    print("  (Placeholder — actual generation in design_ood_sample.py)")
    print("  Scheme: pre-registered stratified sample from 10^7–10^12")
    print("  Training set: same as random split train set")

    results['large_ood'] = {
        'note': 'Placeholder — samples generated in design_ood_sample.py',
        'train_set': 'same as random split',
        'test_range': '10^7 to 10^12',
    }

    # ═══ Decile balance check ═══
    print("\n─── Decile balance in bit-length holdout ───")
    for target_dec in ['stopping_time_residual_decile']:
        col = df[target_dec].values
        print(f"  {target_dec}:")
        for split_name, idx in [('train', train_idx_bl), ('test', test_idx_bl)]:
            counts = np.bincount(col[idx], minlength=10)
            pcts = counts / counts.sum() * 100
            imbalance = pcts.max() - pcts.min()
            print(f"    {split_name}: min={pcts.min():.1f}%, max={pcts.max():.1f}%, "
                  f"imbalance={imbalance:.1f}pp")

    # ═══ Save results ═══
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results['seed'] = SEED
    results['total_n'] = N
    results['residue_holdout_classes'] = sorted(holdout_residues)

    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved split indices to {SPLITS_DIR}/")
    print(f"Saved analysis to {RESULTS_PATH}")


if __name__ == '__main__':
    main()
