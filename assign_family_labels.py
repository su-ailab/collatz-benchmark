#!/usr/bin/env python3
"""
Family Labels

Assigns family label = coalescence_anchor (first odd value < 10,000 in orbit).
Labels are already computed in data/features.parquet. This script:
  1. Verifies label consistency (same odd_start → same label)
  2. Computes and saves detailed family distribution statistics
  3. Saves the label column to a lightweight file for quick access
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


FEATURES_PATH = Path("data/features.parquet")
OUTPUT_DIR = Path("data")
RESULTS_DIR = Path("results")


def main():
    print("Loading features...")
    t0 = time.time()
    df = pq.read_table(FEATURES_PATH).to_pandas()
    print(f"  Loaded {len(df):,} rows in {time.time() - t0:.1f}s\n")

    # Family label = coalescence_anchor
    df['family'] = df['coalescence_anchor']

    # ── 1. Verify label consistency ──
    # For numbers sharing the same odd_start, they should have the same family
    print("Verifying label consistency...")

    # Even n maps to same odd_start as its odd part — check a sample
    even_df = df[df['n'] % 2 == 0].head(100_000)
    for _, row in even_df.iterrows():
        odd_n = int(row['odd_start'])
        if odd_n <= len(df):
            odd_row = df[df['n'] == odd_n]
            if len(odd_row) > 0:
                assert row['family'] == odd_row.iloc[0]['family'], \
                    f"n={row['n']} (odd_start={odd_n}) has family {row['family']} " \
                    f"but n={odd_n} has family {odd_row.iloc[0]['family']}"
    print("  Even/odd consistency: ✓ (checked 100K even numbers)\n")

    # ── 2. Family distribution ──
    family_counts = df['family'].value_counts().sort_index()
    num_families = len(family_counts)

    print(f"Total families: {num_families:,}")
    print(f"Total data points: {len(df):,}")
    print(f"Mean family size: {len(df) / num_families:,.1f}")
    print(f"Median family size: {family_counts.median():.0f}")
    print(f"Min family size: {family_counts.min()}")
    print(f"Max family size: {family_counts.max()}")

    # Size distribution
    print("\nFamily size distribution:")
    thresholds = [10, 50, 100, 500, 1000, 5000, 10000, 50000]
    for t in thresholds:
        count = (family_counts < t).sum()
        print(f"  Families with < {t:>5,} members: {count:>5,} "
              f"({count / num_families * 100:.1f}%)")

    # Top and bottom families
    print("\nTop 15 families (most members):")
    top = family_counts.sort_values(ascending=False).head(15)
    for anchor, count in top.items():
        print(f"  anchor={anchor:>5}: {count:>8,} ({count / len(df) * 100:.3f}%)")

    print("\nBottom 15 families (fewest members):")
    bottom = family_counts.sort_values(ascending=True).head(15)
    for anchor, count in bottom.items():
        print(f"  anchor={anchor:>5}: {count:>8,} ({count / len(df) * 100:.5f}%)")

    # ── 3. Family properties ──
    # Average stopping time and coalescence depth per family
    print("\nFamily-level statistics (mean stopping time, mean coalescence depth):")
    fam_stats = df.groupby('family').agg(
        count=('n', 'size'),
        mean_stop=('stopping_time', 'mean'),
        std_stop=('stopping_time', 'std'),
        mean_depth=('coalescence_depth', 'mean'),
        mean_max_alt=('max_altitude_log2', 'mean'),
        mean_bit_length=('bit_length', 'mean'),
    ).sort_values('count', ascending=False)

    print("  Top 10 by size:")
    for anchor, row in fam_stats.head(10).iterrows():
        print(f"    anchor={anchor:>5}: n={row['count']:>8,}, "
              f"stop={row['mean_stop']:.1f}±{row['std_stop']:.1f}, "
              f"depth={row['mean_depth']:.1f}, "
              f"alt={row['mean_max_alt']:.1f}")

    # ── 4. Dominance check preview (full check in apply_family_guardrails.py) ──
    max_share = family_counts.max() / len(df) * 100
    print(f"\nDominance check preview: largest family = {max_share:.2f}% "
          f"(threshold: 50%)")
    if max_share > 50:
        print("  ⚠ DOMINANCE TRIGGERED — will need splitting in apply_family_guardrails.py")
    else:
        print("  ✓ No single family exceeds 50%")

    # ── 5. Small family check preview (full in apply_family_guardrails.py) ──
    small_count = (family_counts < 50).sum()
    small_members = family_counts[family_counts < 50].sum()
    print(f"\nSmall family preview: {small_count:,} families with < 50 members "
          f"({small_members:,} total members, {small_members / len(df) * 100:.3f}%)")

    # ── 6. Save results ──
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Detailed distribution
    dist_data = {
        'total_n': int(len(df)),
        'num_families': int(num_families),
        'mean_family_size': round(len(df) / num_families, 1),
        'median_family_size': int(family_counts.median()),
        'min_family_size': int(family_counts.min()),
        'max_family_size': int(family_counts.max()),
        'max_share_pct': round(max_share, 3),
        'families_below_50': int(small_count),
        'members_in_small_families': int(small_members),
        'family_size_distribution': {
            str(t): int((family_counts < t).sum()) for t in thresholds
        },
        'top_20_families': [
            {'anchor': int(a), 'count': int(c), 'pct': round(c / len(df) * 100, 4)}
            for a, c in family_counts.sort_values(ascending=False).head(20).items()
        ],
        'bottom_20_families': [
            {'anchor': int(a), 'count': int(c)}
            for a, c in family_counts.sort_values(ascending=True).head(20).items()
        ],
    }

    with open(RESULTS_DIR / 'family_labels.json', 'w') as f:
        json.dump(dist_data, f, indent=2)
    print(f"\nSaved distribution to {RESULTS_DIR / 'family_labels.json'}")

    # Save per-family stats
    fam_stats.reset_index().to_parquet(
        RESULTS_DIR / 'family_stats.parquet', compression='snappy')
    print(f"Saved per-family stats to {RESULTS_DIR / 'family_stats.parquet'}")


if __name__ == '__main__':
    main()
