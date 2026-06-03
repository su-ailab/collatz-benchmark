#!/usr/bin/env python3
"""
Family Complexity Guardrails

1. Minimum support: merge anchors with < 50 members into "Other" (label = 0)
2. Dominance check: if any anchor > 50% of data, split by coalescence_depth
3. Save guarded family labels back to features dataset
4. Save guardrail analysis to results/
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

FEATURES_PATH = Path("data/features.parquet")
OUTPUT_PATH = Path("data/features_guarded.parquet")
RESULTS_PATH = Path("results/family_guardrails.json")
MIN_SUPPORT = 50
DOMINANCE_THRESHOLD = 0.50  # 50%


def main():
    print("Loading features...")
    t0 = time.time()
    df = pq.read_table(FEATURES_PATH).to_pandas()
    N = len(df)
    print(f"  {N:,} rows loaded in {time.time() - t0:.1f}s\n")

    family_col = df['coalescence_anchor'].copy()
    original_families = family_col.nunique()
    original_counts = family_col.value_counts()

    # ═══ Step 1: Minimum support — merge small families into "Other" (0) ═══
    print(f"Step 1: Minimum support (threshold = {MIN_SUPPORT})")
    small_families = original_counts[original_counts < MIN_SUPPORT].index
    small_count = len(small_families)
    small_members = original_counts[small_families].sum()

    print(f"  Families below threshold: {small_count:,} / {original_families:,}")
    print(f"  Members affected: {small_members:,} ({small_members / N * 100:.3f}%)")

    # Use 0 as "Other" label (no valid anchor is 0 since all anchors are odd > 0)
    family_guarded = family_col.copy()
    family_guarded[family_guarded.isin(small_families)] = 0

    surviving = family_guarded.nunique()
    print(f"  Families after merge: {surviving:,} (including 'Other')")

    # ═══ Step 2: Dominance check ═══
    print(f"\nStep 2: Dominance check (threshold = {DOMINANCE_THRESHOLD * 100:.0f}%)")
    guarded_counts = family_guarded.value_counts()
    max_family = guarded_counts.idxmax()
    max_share = guarded_counts.max() / N

    print(f"  Largest family: anchor={max_family}, "
          f"count={guarded_counts.max():,} ({max_share * 100:.2f}%)")

    split_info = None
    if max_share > DOMINANCE_THRESHOLD:
        print(f"  ⚠ DOMINANCE TRIGGERED — splitting by coalescence_depth")
        # Split the dominant family by depth quartiles
        dom_mask = family_guarded == max_family
        dom_depths = df.loc[dom_mask, 'coalescence_depth']
        quartiles = dom_depths.quantile([0.25, 0.5, 0.75]).values

        # Create sub-labels: anchor * 10 + quartile_bin
        bins = np.digitize(dom_depths, quartiles)  # 0,1,2,3
        # Use negative labels for sub-buckets to avoid collision
        sub_labels = -(max_family * 10 + bins)
        family_guarded[dom_mask] = sub_labels

        split_info = {
            'dominant_anchor': int(max_family),
            'original_count': int(guarded_counts.max()),
            'original_share_pct': round(max_share * 100, 2),
            'depth_quartiles': quartiles.tolist(),
            'sub_bucket_counts': family_guarded[dom_mask].value_counts().to_dict(),
        }
        print(f"    Depth quartiles: {quartiles}")
        for label, cnt in sorted(family_guarded[dom_mask].value_counts().items()):
            print(f"    Sub-bucket {label}: {cnt:,}")
    else:
        print(f"  ✓ No family exceeds {DOMINANCE_THRESHOLD * 100:.0f}%")

    # ═══ Step 3: Final distribution ═══
    final_counts = family_guarded.value_counts()
    final_families = final_counts[final_counts.index != 0]  # exclude "Other"
    other_count = final_counts.get(0, 0)

    print(f"\n═══ Final Family Distribution ═══")
    print(f"  Real families: {len(final_families):,}")
    print(f"  'Other' bucket: {other_count:,} members ({other_count / N * 100:.3f}%)")
    print(f"  Total labels: {family_guarded.nunique():,}")

    print(f"\n  Size statistics (excluding 'Other'):")
    print(f"    Min: {final_families.min():,}")
    print(f"    Max: {final_families.max():,}")
    print(f"    Mean: {final_families.mean():,.1f}")
    print(f"    Median: {final_families.median():,.0f}")

    print(f"\n  Top 10 families:")
    for label, count in final_families.sort_values(ascending=False).head(10).items():
        print(f"    family={label:>5}: {count:>8,} ({count / N * 100:.3f}%)")

    # Verify no family exceeds dominance threshold after guardrails
    post_max_share = final_counts.max() / N
    print(f"\n  Post-guardrail max share: {post_max_share * 100:.2f}%")
    assert post_max_share <= DOMINANCE_THRESHOLD, \
        f"Dominance still exceeded after guardrails: {post_max_share * 100:.2f}%"
    print(f"  ✓ Dominance check passed")

    # ═══ Step 4: Save ═══
    df['family_guarded'] = family_guarded.astype(np.int16)

    # Write to new parquet file
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, OUTPUT_PATH, compression='snappy')
    print(f"\n  Saved guarded features to {OUTPUT_PATH}")
    print(f"  File size: {OUTPUT_PATH.stat().st_size / 1e6:.1f} MB")

    # Save guardrail analysis
    results = {
        'min_support_threshold': MIN_SUPPORT,
        'dominance_threshold_pct': DOMINANCE_THRESHOLD * 100,
        'original_families': int(original_families),
        'families_merged_to_other': int(small_count),
        'members_in_other': int(small_members),
        'other_share_pct': round(other_count / N * 100, 3),
        'families_after_merge': int(len(final_families)),
        'total_labels': int(family_guarded.nunique()),
        'dominance_triggered': split_info is not None,
        'split_info': split_info,
        'post_guardrail_max_share_pct': round(post_max_share * 100, 3),
        'final_size_stats': {
            'min': int(final_families.min()),
            'max': int(final_families.max()),
            'mean': round(float(final_families.mean()), 1),
            'median': int(final_families.median()),
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved guardrail analysis to {RESULTS_PATH}")


if __name__ == '__main__':
    main()
