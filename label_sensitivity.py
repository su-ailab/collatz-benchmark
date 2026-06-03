#!/usr/bin/env python3
"""
Label-structure sensitivity to the family-grouping knobs.

Tests how robust the family construction is to the anchor seed range,
top-K, and min-support. Reusing the trained checkpoint cannot give per-config model
F1 (the model's 101-class head is tied to the current grouping), so this reports
LABEL-STRUCTURE stability instead -- a property of the labeling itself, computed by
re-grouping the existing per-number coalescence-anchor labels. No retraining, no
orbit regeneration.

For each (min_support, top_k) we report: number of named family classes kept,
coverage = fraction of data in named families (= 1 - Other share), and the
median/largest named-family size. Seed-range robustness is reported separately
(already in results/family_stability.json).

Saves results/label_sensitivity.json.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/label_sensitivity.json")

def main():
    # raw per-number family = coalescence anchor (pre-grouping)
    df = pd.read_parquet("data/features_final.parquet", columns=['family_guarded'])
    raw = df['family_guarded'].values
    N = len(raw)
    vc = pd.Series(raw).value_counts()           # anchor -> count, descending
    print(f"N={N:,}, distinct raw anchors={len(vc):,}", flush=True)

    grid = {}
    for min_support in [25, 50, 100]:
        # families surviving the min-support guardrail
        survivors = vc[vc >= min_support]
        merged_small = int((vc[vc < min_support]).sum())   # folded into Other by min-support
        for top_k in [50, 100, 200]:
            kept = survivors.iloc[:top_k]                  # top-k of the survivors
            n_named = int(len(kept))
            named_members = int(kept.sum())
            coverage = named_members / N                    # fraction in named classes
            other_share = 1.0 - coverage
            key = f"minsup{min_support}_top{top_k}"
            grid[key] = {
                'min_support': min_support, 'top_k': top_k,
                'n_named_classes': n_named,
                'n_classes_total': n_named + 1,             # + Other
                'named_coverage': round(coverage, 4),
                'other_share': round(other_share, 4),
                'named_median_size': int(kept.median()) if n_named else 0,
                'named_largest_size': int(kept.iloc[0]) if n_named else 0,
                'named_smallest_size': int(kept.iloc[-1]) if n_named else 0,
            }
            print(f"  {key}: named={n_named} coverage={coverage:.3f} other={other_share:.3f}", flush=True)

    out = {
        'description': 'Label-structure sensitivity (re-grouping only, no retrain). '
                       'Shows how the family labeling responds to min-support and top-K; '
                       'seed-range robustness is in results/family_stability.json.',
        'N': int(N),
        'distinct_raw_anchors': int(len(vc)),
        'current_config': 'minsup50_top100',
        'grid': grid,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
