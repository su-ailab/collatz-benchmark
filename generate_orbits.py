#!/usr/bin/env python3
"""
Odd-Only Collatz Orbit Generator

Computes odd-only Collatz orbits for all n = 1..10^7 using multiprocessing.
Saves orbit summaries and prefixes as chunked Parquet files to data/orbits/.

Odd-only map: x_{t+1} = (3x_t + 1) / 2^{v_2(3x_t + 1)}

For even starting values, reduces to odd part first, then follows the odd-only map.
All orbits terminate at 1 (verified for n < 10^18).

Output per chunk (Parquet):
  - n (int32): original starting value
  - odd_start (int32): odd part of n (= n if n is odd)
  - stopping_time (int32): number of odd-only steps to reach 1
  - max_altitude_str (string): exact max orbit value (can exceed int64)
  - max_altitude_log2 (int32): bit length of max altitude
  - orbit_prefix_0..39 (int64): first 40 values of odd-only orbit (0-padded)
  - v2_prefix_0..39 (int32): first 40 halving exponents (0-padded)
"""

import multiprocessing as mp
import time
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# ── Configuration ──────────────────────────────────────────────────────────
MAX_N = 10_000_000
PREFIX_LEN = 40
CHUNK_SIZE = 100_000
NUM_WORKERS = max(1, mp.cpu_count() - 1)
OUTPUT_DIR = Path("data/orbits")


# ── Core orbit computation ─────────────────────────────────────────────────

def odd_only_orbit(n):
    """
    Compute the odd-only Collatz orbit starting from n.

    Returns (odd_start, stopping_time, max_altitude, orbit_prefix, v2_prefix).
    orbit_prefix includes the starting odd value and (if short enough) the final 1.
    v2_prefix[i] = v_2(3 * orbit[i] + 1), the halving exponent at step i.
    """
    # Reduce even n to its odd part
    if n % 2 == 0:
        n >>= (n & -n).bit_length() - 1

    odd_start = n
    x = n
    max_alt = x
    steps = 0
    prefix = [x]
    v2_pref = []

    while x != 1:
        y = 3 * x + 1
        v = (y & -y).bit_length() - 1
        x = y >> v
        steps += 1

        if x > max_alt:
            max_alt = x
        if len(prefix) < PREFIX_LEN:
            prefix.append(x)
        if len(v2_pref) < PREFIX_LEN:
            v2_pref.append(v)

    return (odd_start, steps, max_alt, prefix, v2_pref)


# ── Chunk processing ───────────────────────────────────────────────────────

def process_chunk(chunk_range):
    """Compute orbits for n in [start, end]. Returns columnar arrays."""
    start, end = chunk_range
    size = end - start + 1

    ns = np.arange(start, end + 1, dtype=np.int32)
    odd_starts = np.empty(size, dtype=np.int32)
    stopping_times = np.empty(size, dtype=np.int32)
    max_alt_strs = []
    max_alt_log2s = np.empty(size, dtype=np.int32)
    prefixes = np.zeros((size, PREFIX_LEN), dtype=np.int64)
    v2_prefixes = np.zeros((size, PREFIX_LEN), dtype=np.int32)

    for i, n in enumerate(range(start, end + 1)):
        os_, st, ma, pref, v2p = odd_only_orbit(n)

        odd_starts[i] = os_
        stopping_times[i] = st
        max_alt_strs.append(str(ma))
        max_alt_log2s[i] = ma.bit_length()

        pref_len = len(pref)
        prefixes[i, :pref_len] = pref
        v2_len = len(v2p)
        v2_prefixes[i, :v2_len] = v2p

    return (ns, odd_starts, stopping_times, max_alt_strs,
            max_alt_log2s, prefixes, v2_prefixes)


def save_chunk_parquet(chunk_data, chunk_idx, output_dir):
    """Write one chunk to a Parquet file."""
    (ns, odd_starts, stopping_times, max_alt_strs,
     max_alt_log2s, prefixes, v2_prefixes) = chunk_data

    columns = {
        'n': pa.array(ns),
        'odd_start': pa.array(odd_starts),
        'stopping_time': pa.array(stopping_times),
        'max_altitude_str': pa.array(max_alt_strs, type=pa.string()),
        'max_altitude_log2': pa.array(max_alt_log2s),
    }

    for j in range(PREFIX_LEN):
        columns[f'orbit_prefix_{j}'] = pa.array(prefixes[:, j])
        columns[f'v2_prefix_{j}'] = pa.array(v2_prefixes[:, j])

    table = pa.table(columns)
    pq.write_table(table, output_dir / f'chunk_{chunk_idx:04d}.parquet',
                    compression='snappy')


# ── Sanity checks ──────────────────────────────────────────────────────────

def run_sanity_checks():
    """Verify known orbits before launching the full run."""
    print("Running sanity checks...")

    # n=1: trivial orbit
    os1, st1, ma1, p1, v1 = odd_only_orbit(1)
    assert os1 == 1 and st1 == 0 and ma1 == 1 and p1 == [1] and v1 == []
    print(f"  n=1:  orbit={p1}, stop={st1} ✓")

    # n=7: [7,11,17,13,5,1], stop=5, v2=[1,1,2,3,4]
    os7, st7, ma7, p7, v7 = odd_only_orbit(7)
    assert p7 == [7, 11, 17, 13, 5, 1] and st7 == 5
    assert v7 == [1, 1, 2, 3, 4]
    assert ma7 == 17
    print(f"  n=7:  orbit={p7}, stop={st7}, v2={v7} ✓")

    # n=27: famous delay record — odd-only stopping time should be 41
    os27, st27, ma27, p27, _ = odd_only_orbit(27)
    print(f"  n=27: stop={st27}, max_alt={ma27}, prefix[:5]={p27[:5]}")
    assert st27 == 41, f"n=27 stopping time expected 41, got {st27}"
    print(f"  n=27: stop=41 ✓")

    # Even n: orbit of 6 should equal orbit of 3
    os6, st6, ma6, p6, v6 = odd_only_orbit(6)
    os3, st3, ma3, p3, v3 = odd_only_orbit(3)
    assert os6 == 3 and st6 == st3 and p6 == p3 and v6 == v3
    print(f"  n=6:  odd_start=3, matches n=3 orbit ✓")

    print("All sanity checks passed!\n")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    test_mode = '--test' in sys.argv
    max_n = 1_000 if test_mode else MAX_N
    chunk_size = 100 if test_mode else CHUNK_SIZE

    if test_mode:
        print("═══ TEST MODE: n = 1..1,000 ═══\n")

    run_sanity_checks()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build chunk list
    chunks = []
    for start in range(1, max_n + 1, chunk_size):
        end = min(start + chunk_size - 1, max_n)
        chunks.append((start, end))

    num_workers = min(NUM_WORKERS, len(chunks))
    print(f"Generating odd-only orbits for n = 1..{max_n:,}")
    print(f"  Chunks: {len(chunks)} × {chunk_size:,}")
    print(f"  Workers: {num_workers}")
    print(f"  Prefix length: {PREFIX_LEN}")
    print(f"  Output: {OUTPUT_DIR}/\n")

    t0 = time.time()

    with mp.Pool(num_workers) as pool:
        for chunk_idx, chunk_data in enumerate(pool.imap(process_chunk, chunks)):
            save_chunk_parquet(chunk_data, chunk_idx, OUTPUT_DIR)

            if (chunk_idx + 1) % 10 == 0 or (chunk_idx + 1) == len(chunks):
                elapsed = time.time() - t0
                done = min((chunk_idx + 1) * chunk_size, max_n)
                pct = done / max_n * 100
                rate = done / elapsed if elapsed > 0 else 0
                eta = (max_n - done) / rate if rate > 0 else 0
                print(f"  [{pct:5.1f}%] {done:>10,} / {max_n:,}  "
                      f"({elapsed:.1f}s, {rate:,.0f} n/s, ETA {eta:.0f}s)")

    total_time = time.time() - t0

    # Write metadata
    metadata = {
        'max_n': max_n,
        'prefix_length': PREFIX_LEN,
        'chunk_size': chunk_size,
        'num_chunks': len(chunks),
        'num_workers': num_workers,
        'total_time_seconds': round(total_time, 2),
        'rate_per_second': round(max_n / total_time, 0),
        'output_dir': str(OUTPUT_DIR),
        'test_mode': test_mode,
    }

    meta_path = OUTPUT_DIR / 'metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone! {max_n:,} orbits in {total_time:.1f}s "
          f"({max_n / total_time:,.0f} n/s)")
    print(f"Metadata saved to {meta_path}")

    # Report file sizes
    total_bytes = sum(f.stat().st_size for f in OUTPUT_DIR.glob('*.parquet'))
    print(f"Total Parquet size: {total_bytes / 1e6:.1f} MB "
          f"({len(chunks)} files)")


if __name__ == '__main__':
    main()
