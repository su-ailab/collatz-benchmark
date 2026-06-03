#!/usr/bin/env python3
"""
Anchor Vocabulary (Predeclared Set — Option B)

Computes orbits of n = 1..10^4, collects all odd values below 10,000
that appear in any of those orbits. This set is the canonical anchor
vocabulary used for family labeling.

The anchor set is intrinsic: derived from a tiny seed range, not from
training data. The same label applies to any n regardless of split.
"""

import json
import time
from pathlib import Path
from generate_orbits import odd_only_orbit


SEED_MAX = 10_000
ANCHOR_THRESHOLD = 10_000
OUTPUT_PATH = Path("data/anchor_vocabulary.json")


def collect_anchors():
    """Collect all odd values < ANCHOR_THRESHOLD from orbits of n=1..SEED_MAX."""
    anchors = set()
    orbit_stats = {
        'total_seed_values': SEED_MAX,
        'odd_seed_values': 0,
        'total_orbit_values_scanned': 0,
    }

    for n in range(1, SEED_MAX + 1):
        # Get full orbit (not just prefix — need all values for anchor collection)
        # Recompute full orbit since generate_orbits only saves prefix
        if n % 2 == 0:
            # Reduce to odd part
            x = n
            while x % 2 == 0:
                x >>= 1
        else:
            x = n
            orbit_stats['odd_seed_values'] += 1

        # Walk the full odd-only orbit
        while x != 1:
            orbit_stats['total_orbit_values_scanned'] += 1
            if x < ANCHOR_THRESHOLD and x % 2 == 1:
                anchors.add(x)
            y = 3 * x + 1
            v = (y & -y).bit_length() - 1
            x = y >> v

        # Include 1 as an anchor
        anchors.add(1)

    return sorted(anchors), orbit_stats


def main():
    print(f"Computing anchor vocabulary from orbits of n = 1..{SEED_MAX:,}")
    print(f"Anchor threshold: odd values < {ANCHOR_THRESHOLD:,}\n")

    t0 = time.time()
    anchors, stats = collect_anchors()
    elapsed = time.time() - t0

    print(f"Found {len(anchors)} anchors in {elapsed:.2f}s")
    print(f"  Odd seed values: {stats['odd_seed_values']}")
    print(f"  Total orbit values scanned: {stats['total_orbit_values_scanned']:,}")
    print(f"  Anchor range: {anchors[0]} to {anchors[-1]}")
    print(f"  First 20: {anchors[:20]}")
    print(f"  Last 10: {anchors[-10:]}")

    # Distribution by magnitude bands
    bands = [(1, 10), (10, 100), (100, 1000), (1000, 10000)]
    print("\n  Distribution by magnitude:")
    for lo, hi in bands:
        count = sum(1 for a in anchors if lo <= a < hi)
        print(f"    [{lo:>5}, {hi:>5}): {count} anchors")

    # Check: is every odd number < 10000 an anchor, or only some?
    all_odd_below = set(range(1, ANCHOR_THRESHOLD, 2))
    missing = all_odd_below - set(anchors)
    extra = set(anchors) - all_odd_below
    print(f"\n  Odd numbers < {ANCHOR_THRESHOLD}: {len(all_odd_below)}")
    print(f"  Anchors found: {len(anchors)}")
    print(f"  Missing (odd < 10000 NOT in any orbit): {len(missing)}")
    if missing:
        missing_sorted = sorted(missing)
        print(f"    Examples: {missing_sorted[:20]}")
    print(f"  Extra (even anchors — should be 0): {len(extra)}")

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result = {
        'description': 'Canonical anchor vocabulary (Option B: Predeclared Set)',
        'seed_range': f'1..{SEED_MAX}',
        'anchor_threshold': ANCHOR_THRESHOLD,
        'num_anchors': len(anchors),
        'anchors': anchors,
        'stats': stats,
        'computation_time_seconds': round(elapsed, 2),
    }

    with open(OUTPUT_PATH, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
