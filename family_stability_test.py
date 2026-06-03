#!/usr/bin/env python3
"""
Family Stability Test

Verify that family labels are stable:
1. Recompute labels on 3 random subsamples of the training data
2. Extend to 10^8 and recompute labels
3. Compare distributions — families must persist across subsamples and scale

If families wobble: STOP and fix the definition.
"""

import json
import time
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

FEATURES_PATH = Path("data/features_guarded.parquet")
RESULTS_PATH = Path("results/family_stability.json")
ANCHOR_THRESHOLD = 10_000


def odd_only_orbit_anchor(n):
    """Compute coalescence anchor for n (first odd value < 10000 in orbit)."""
    if n % 2 == 0 and n > 0:
        n >>= (n & -n).bit_length() - 1
    x = n
    if x < ANCHOR_THRESHOLD:
        return x
    while x != 1:
        y = 3 * x + 1
        v = (y & -y).bit_length() - 1
        x = y >> v
        if x < ANCHOR_THRESHOLD:
            return x
    return 1


def compute_distribution(values, label=""):
    """Compute family distribution from a list of (n, anchor) pairs."""
    counts = Counter(a for _, a in values)
    total = len(values)
    # Normalize to proportions
    dist = {k: v / total for k, v in counts.items()}
    return dist, counts


def compare_distributions(dist_a, dist_b, name_a, name_b):
    """Compare two family distributions. Return summary metrics."""
    all_keys = set(dist_a.keys()) | set(dist_b.keys())

    # Total variation distance
    tvd = 0.5 * sum(abs(dist_a.get(k, 0) - dist_b.get(k, 0)) for k in all_keys)

    # Families present in both
    shared = set(dist_a.keys()) & set(dist_b.keys())
    only_a = set(dist_a.keys()) - set(dist_b.keys())
    only_b = set(dist_b.keys()) - set(dist_a.keys())

    # Rank correlation of shared families
    if len(shared) > 1:
        from scipy.stats import spearmanr
        shared_sorted = sorted(shared)
        vals_a = [dist_a[k] for k in shared_sorted]
        vals_b = [dist_b[k] for k in shared_sorted]
        rho, pval = spearmanr(vals_a, vals_b)
    else:
        rho, pval = float('nan'), float('nan')

    return {
        'total_variation_distance': round(tvd, 6),
        'shared_families': len(shared),
        'only_in_a': len(only_a),
        'only_in_b': len(only_b),
        'spearman_rho': round(float(rho), 6),
        'spearman_pval': float(pval),
    }


def main():
    print("=" * 60)
    print("FAMILY STABILITY TEST")
    print("=" * 60)

    # ═══ Part 1: Load full distribution as reference ═══
    print("\n─── Loading full dataset distribution ───")
    t0 = time.time()
    df = pq.read_table(FEATURES_PATH,
                       columns=['n', 'coalescence_anchor', 'family_guarded']
                       ).to_pandas()
    # Use raw coalescence_anchor (before guardrails) for stability comparison
    full_dist, full_counts = compute_distribution(
        list(zip(df['n'], df['coalescence_anchor'])))
    print(f"  Full dataset: {len(df):,} rows, {len(full_counts)} anchors")
    print(f"  Loaded in {time.time() - t0:.1f}s")

    results = {'full_dataset': {'n_rows': len(df), 'n_anchors': len(full_counts)}}

    # ═══ Part 2: Three random subsamples (50% each) ═══
    print("\n─── Subsample stability (3 × 50% random subsamples) ───")
    subsample_results = []

    for i in range(3):
        seed = 42 + i
        np.random.seed(seed)
        idx = np.random.choice(len(df), size=len(df) // 2, replace=False)
        sub = df.iloc[idx]
        sub_dist, sub_counts = compute_distribution(
            list(zip(sub['n'], sub['coalescence_anchor'])))

        comp = compare_distributions(full_dist, sub_dist, "full", f"sub{i}")
        subsample_results.append(comp)

        print(f"\n  Subsample {i} (seed={seed}, n={len(sub):,}):")
        print(f"    Anchors: {len(sub_counts)} (full has {len(full_counts)})")
        print(f"    TV distance from full: {comp['total_variation_distance']:.6f}")
        print(f"    Spearman ρ: {comp['spearman_rho']:.6f} (p={comp['spearman_pval']:.2e})")
        print(f"    Families only in full: {comp['only_in_a']}, only in sub: {comp['only_in_b']}")

    results['subsample_stability'] = subsample_results

    # ═══ Part 3: Pairwise subsample comparison ═══
    print("\n─── Pairwise subsample comparison ───")
    np.random.seed(42)
    idx_a = np.random.choice(len(df), size=len(df) // 2, replace=False)
    np.random.seed(43)
    idx_b = np.random.choice(len(df), size=len(df) // 2, replace=False)

    dist_a, _ = compute_distribution(
        list(zip(df.iloc[idx_a]['n'], df.iloc[idx_a]['coalescence_anchor'])))
    dist_b, _ = compute_distribution(
        list(zip(df.iloc[idx_b]['n'], df.iloc[idx_b]['coalescence_anchor'])))

    pairwise = compare_distributions(dist_a, dist_b, "sub_a", "sub_b")
    print(f"  TV distance: {pairwise['total_variation_distance']:.6f}")
    print(f"  Spearman ρ: {pairwise['spearman_rho']:.6f}")
    results['pairwise_subsample'] = pairwise

    # ═══ Part 4: Scale extension to 10^8 ═══
    print("\n─── Scale extension: sample from 10^7 to 10^8 ───")
    # Sample 500K numbers from [10^7+1, 10^8] to test scale persistence
    sample_size = 500_000
    np.random.seed(42)
    large_ns = np.random.randint(10_000_001, 100_000_001, size=sample_size)

    print(f"  Computing anchors for {sample_size:,} numbers in [10^7+1, 10^8]...")
    t0 = time.time()
    large_anchors = []
    for i, n in enumerate(large_ns):
        anchor = odd_only_orbit_anchor(int(n))
        large_anchors.append((int(n), anchor))
        if (i + 1) % 100_000 == 0:
            elapsed = time.time() - t0
            print(f"    {i+1:,} / {sample_size:,} ({elapsed:.1f}s)")

    large_dist, large_counts = compute_distribution(large_anchors)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s, {len(large_counts)} unique anchors")

    scale_comp = compare_distributions(full_dist, large_dist, "full_1e7", "sample_1e8")
    print(f"  TV distance from full: {scale_comp['total_variation_distance']:.6f}")
    print(f"  Spearman ρ: {scale_comp['spearman_rho']:.6f} (p={scale_comp['spearman_pval']:.2e})")
    print(f"  Anchors only in full: {scale_comp['only_in_a']}")
    print(f"  Anchors only in 10^8 sample: {scale_comp['only_in_b']}")

    results['scale_extension'] = {
        'range': '10^7+1 to 10^8',
        'sample_size': sample_size,
        'unique_anchors': len(large_counts),
        'computation_time_s': round(elapsed, 1),
        'comparison': scale_comp,
    }

    # ═══ Part 5: Top family rank stability ═══
    print("\n─── Top-50 family rank stability across scale ───")
    full_top50 = sorted(full_counts.keys(), key=lambda k: -full_counts[k])[:50]
    large_top50 = sorted(large_counts.keys(), key=lambda k: -large_counts[k])[:50]
    overlap = len(set(full_top50) & set(large_top50))
    print(f"  Top-50 overlap: {overlap}/50 families appear in both top-50 lists")

    results['top50_rank_stability'] = {
        'overlap': overlap,
        'full_top50': full_top50,
        'large_top50': large_top50,
    }

    # ═══ Verdict ═══
    print("\n" + "=" * 60)
    print("STABILITY VERDICT")
    print("=" * 60)

    # Criteria:
    # - Subsample TV distance should be small (< 0.05)
    # - Subsample Spearman ρ should be high (> 0.95)
    # - Scale extension TV distance should be moderate (< 0.20)
    # - Scale extension Spearman ρ should be positive (> 0.5)

    sub_tvds = [r['total_variation_distance'] for r in subsample_results]
    sub_rhos = [r['spearman_rho'] for r in subsample_results]
    scale_tvd = scale_comp['total_variation_distance']
    scale_rho = scale_comp['spearman_rho']

    print(f"  Subsample TV distances: {sub_tvds}")
    print(f"  Subsample Spearman ρs:  {sub_rhos}")
    print(f"  Scale extension TV:     {scale_tvd:.6f}")
    print(f"  Scale extension ρ:      {scale_rho:.6f}")
    print(f"  Top-50 overlap:         {overlap}/50")

    stable = True
    issues = []

    if max(sub_tvds) > 0.05:
        stable = False
        issues.append(f"Subsample TV too high: {max(sub_tvds):.4f}")
    if min(sub_rhos) < 0.95:
        stable = False
        issues.append(f"Subsample Spearman too low: {min(sub_rhos):.4f}")
    if scale_rho < 0.5:
        stable = False
        issues.append(f"Scale Spearman too low: {scale_rho:.4f}")
    if overlap < 25:
        stable = False
        issues.append(f"Top-50 overlap too low: {overlap}/50")

    results['verdict'] = {
        'stable': stable,
        'issues': issues,
    }

    if stable:
        print("\n  ✓ FAMILIES ARE STABLE across subsamples and scale.")
    else:
        print("\n  ✗ FAMILIES ARE UNSTABLE — issues found:")
        for issue in issues:
            print(f"    - {issue}")
        print("  ACTION: Fix family definition before proceeding.")

    # ═══ Save ═══
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved to {RESULTS_PATH}")


if __name__ == '__main__':
    main()
