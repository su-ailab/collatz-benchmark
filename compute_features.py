#!/usr/bin/env python3
"""
Feature Computation

For each n = 1..10^7, compute all scalar features in a single orbit walk:
  - Orbit features: stopping_time, max_altitude_log2, coalescence_anchor, coalescence_depth
  - Arithmetic features: bit_length, log2_n, hamming_weight, trailing_zeros,
    longest_run_ones, residues mod {4,8,16,32,3,9,27}, v_2(3n+1)

Saves to data/features.parquet (single file, streamed via ParquetWriter).
Orbit prefix data remains in data/orbits/ from generate_orbits.py.
"""

import multiprocessing as mp
import math
import time
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


MAX_N = 10_000_000
ANCHOR_THRESHOLD = 10_000
CHUNK_SIZE = 100_000
NUM_WORKERS = max(1, mp.cpu_count() - 1)
OUTPUT_PATH = Path("data/features.parquet")


def longest_run_of_ones(n):
    """Count the longest consecutive run of 1-bits in n."""
    k = 0
    while n:
        n &= (n << 1)
        k += 1
    return k


def process_chunk(chunk_range):
    """Compute all features for n in [start, end]. Returns columnar numpy arrays."""
    start, end = chunk_range
    size = end - start + 1

    # Pre-allocate arrays
    ns = np.arange(start, end + 1, dtype=np.int32)
    bit_lengths = np.empty(size, dtype=np.int8)
    log2_ns = np.empty(size, dtype=np.float32)
    hamming_weights = np.empty(size, dtype=np.int8)
    trailing_zeros_ = np.empty(size, dtype=np.int8)
    longest_runs = np.empty(size, dtype=np.int8)
    mod_4 = np.empty(size, dtype=np.int8)
    mod_8 = np.empty(size, dtype=np.int8)
    mod_16 = np.empty(size, dtype=np.int8)
    mod_32 = np.empty(size, dtype=np.int8)
    mod_3 = np.empty(size, dtype=np.int8)
    mod_9 = np.empty(size, dtype=np.int8)
    mod_27 = np.empty(size, dtype=np.int8)
    v2_3n1 = np.empty(size, dtype=np.int8)
    odd_starts = np.empty(size, dtype=np.int32)
    stopping_times = np.empty(size, dtype=np.int16)
    max_alt_log2s = np.empty(size, dtype=np.int16)
    coal_anchors = np.empty(size, dtype=np.int16)
    coal_depths = np.empty(size, dtype=np.int16)

    for i, n in enumerate(range(start, end + 1)):
        # ── Arithmetic features (from original n) ──
        bl = n.bit_length()
        bit_lengths[i] = bl
        log2_ns[i] = math.log2(n) if n > 0 else 0.0
        hamming_weights[i] = bin(n).count('1')

        tz = (n & -n).bit_length() - 1 if n > 0 else 0
        trailing_zeros_[i] = tz
        longest_runs[i] = longest_run_of_ones(n)

        mod_4[i] = n & 3
        mod_8[i] = n & 7
        mod_16[i] = n & 15
        mod_32[i] = n & 31
        mod_3[i] = n % 3
        mod_9[i] = n % 9
        mod_27[i] = n % 27

        # v_2(3n+1)
        y0 = 3 * n + 1
        v2_3n1[i] = (y0 & -y0).bit_length() - 1

        # ── Reduce to odd for orbit walk ──
        x = n
        if n % 2 == 0 and n > 0:
            x >>= tz  # tz = trailing_zeros already computed
        odd_starts[i] = x

        # ── Walk odd-only orbit ──
        max_alt = x
        steps = 0
        anchor = x if x < ANCHOR_THRESHOLD else 0
        depth = 0 if x < ANCHOR_THRESHOLD else -1

        while x != 1:
            y = 3 * x + 1
            v = (y & -y).bit_length() - 1
            x = y >> v
            steps += 1
            if x > max_alt:
                max_alt = x
            if anchor == 0 and x < ANCHOR_THRESHOLD:
                anchor = x
                depth = steps

        # If we reached 1 without finding anchor < 10000 (shouldn't happen,
        # since 1 < 10000, but be safe)
        if anchor == 0:
            anchor = 1
            depth = steps

        stopping_times[i] = steps
        max_alt_log2s[i] = max_alt.bit_length()
        coal_anchors[i] = anchor
        coal_depths[i] = depth

    return (ns, bit_lengths, log2_ns, hamming_weights, trailing_zeros_,
            longest_runs, mod_4, mod_8, mod_16, mod_32, mod_3, mod_9, mod_27,
            v2_3n1, odd_starts, stopping_times, max_alt_log2s,
            coal_anchors, coal_depths)


# ── Parquet schema ──

SCHEMA = pa.schema([
    ('n', pa.int32()),
    ('bit_length', pa.int8()),
    ('log2_n', pa.float32()),
    ('hamming_weight', pa.int8()),
    ('trailing_zeros', pa.int8()),
    ('longest_run_ones', pa.int8()),
    ('mod_4', pa.int8()),
    ('mod_8', pa.int8()),
    ('mod_16', pa.int8()),
    ('mod_32', pa.int8()),
    ('mod_3', pa.int8()),
    ('mod_9', pa.int8()),
    ('mod_27', pa.int8()),
    ('v2_3n_plus_1', pa.int8()),
    ('odd_start', pa.int32()),
    ('stopping_time', pa.int16()),
    ('max_altitude_log2', pa.int16()),
    ('coalescence_anchor', pa.int16()),
    ('coalescence_depth', pa.int16()),
])

COLUMN_NAMES = [f.name for f in SCHEMA]


def chunk_to_table(chunk_data):
    """Convert chunk arrays to a pyarrow Table."""
    arrays = [pa.array(arr) for arr in chunk_data]
    return pa.table(dict(zip(COLUMN_NAMES, arrays)), schema=SCHEMA)


def main():
    test_mode = '--test' in sys.argv
    max_n = 1_000 if test_mode else MAX_N
    chunk_size = 100 if test_mode else CHUNK_SIZE

    if test_mode:
        print("═══ TEST MODE: n = 1..1,000 ═══\n")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    chunks = []
    for start in range(1, max_n + 1, chunk_size):
        end = min(start + chunk_size - 1, max_n)
        chunks.append((start, end))

    num_workers = min(NUM_WORKERS, len(chunks))
    print(f"Computing features for n = 1..{max_n:,}")
    print(f"  Chunks: {len(chunks)} × {chunk_size:,}")
    print(f"  Workers: {num_workers}")
    print(f"  Output: {OUTPUT_PATH}\n")

    t0 = time.time()

    with pq.ParquetWriter(OUTPUT_PATH, SCHEMA, compression='snappy') as writer:
        with mp.Pool(num_workers) as pool:
            for chunk_idx, chunk_data in enumerate(pool.imap(process_chunk, chunks)):
                table = chunk_to_table(chunk_data)
                writer.write_table(table)

                if (chunk_idx + 1) % 10 == 0 or (chunk_idx + 1) == len(chunks):
                    elapsed = time.time() - t0
                    done = min((chunk_idx + 1) * chunk_size, max_n)
                    pct = done / max_n * 100
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (max_n - done) / rate if rate > 0 else 0
                    print(f"  [{pct:5.1f}%] {done:>10,} / {max_n:,}  "
                          f"({elapsed:.1f}s, {rate:,.0f} n/s, ETA {eta:.0f}s)")

    total_time = time.time() - t0

    # ── Summary statistics ──
    print(f"\nDone! {max_n:,} rows in {total_time:.1f}s "
          f"({max_n / total_time:,.0f} n/s)")

    file_size = OUTPUT_PATH.stat().st_size
    print(f"File size: {file_size / 1e6:.1f} MB")

    # Quick stats
    print("\n─── Quick Statistics ───")
    t = pq.read_table(OUTPUT_PATH)
    df = t.to_pandas()

    for col in ['stopping_time', 'max_altitude_log2', 'coalescence_anchor',
                'coalescence_depth', 'bit_length', 'hamming_weight']:
        s = df[col]
        print(f"  {col:25s}: min={s.min():>6}, max={s.max():>6}, "
              f"mean={s.mean():>8.1f}")

    # Coalescence anchor distribution
    anchor_counts = df['coalescence_anchor'].value_counts()
    print(f"\n  Unique coalescence anchors used: {len(anchor_counts)}")
    print(f"  Top 10 anchors:")
    for anchor, count in anchor_counts.head(10).items():
        print(f"    anchor={anchor:>5}: {count:>8,} ({count/len(df)*100:.2f}%)")

    # Sanity checks
    print("\n─── Sanity Checks ───")
    r7 = df[df['n'] == 7].iloc[0]
    assert r7['stopping_time'] == 5 and r7['coalescence_anchor'] == 7
    print(f"  n=7: stop={r7['stopping_time']}, anchor={r7['coalescence_anchor']} ✓")

    r27 = df[df['n'] == 27].iloc[0]
    assert r27['stopping_time'] == 41
    print(f"  n=27: stop={r27['stopping_time']}, anchor={r27['coalescence_anchor']}, "
          f"depth={r27['coalescence_depth']} ✓")

    # Verify n=6 maps to odd_start=3
    r6 = df[df['n'] == 6].iloc[0]
    assert r6['odd_start'] == 3
    print(f"  n=6: odd_start={r6['odd_start']}, anchor={r6['coalescence_anchor']} ✓")

    # Save metadata
    meta = {
        'max_n': max_n,
        'num_features': len(SCHEMA),
        'feature_names': COLUMN_NAMES,
        'anchor_threshold': ANCHOR_THRESHOLD,
        'total_time_seconds': round(total_time, 2),
        'file_size_bytes': file_size,
        'unique_anchors_used': int(len(anchor_counts)),
        'test_mode': test_mode,
    }
    meta_path = OUTPUT_PATH.with_suffix('.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\nMetadata saved to {meta_path}")


if __name__ == '__main__':
    main()
