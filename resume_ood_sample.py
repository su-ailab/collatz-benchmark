#!/usr/bin/env python3
"""
Resume OOD sample generation for large bit-lengths.
Uses micro-batching with subprocess isolation to control memory:
each batch of ~50 orbits runs in a fresh subprocess that exits when done,
releasing all big-integer memory back to the OS.
"""

import json
import time
import math
import subprocess
import sys
import pickle
import tempfile
import multiprocessing as mp
from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ANCHOR_THRESHOLD = 10_000
OUTPUT_DIR = Path("data/ood_sample")
RESULTS_PATH = Path("results/ood_sample_design.json")

BL_MIN = 24
BL_MAX = 40
SEED = 2026
RESIDUE_MOD = 8
MAX_ORBIT_STEPS = 50_000
MICRO_BATCH = 50  # samples per subprocess — keeps memory < 2GB

def samples_for_bl(bl):
    if bl <= 33:
        return 5_000
    elif bl <= 35:
        return 1_000
    elif bl <= 37:
        return 500
    else:
        return 200


# ── Worker code that runs in a subprocess ──
WORKER_CODE = r'''
import sys, pickle, math

ANCHOR_THRESHOLD = 10_000
MAX_ORBIT_STEPS = 50_000

def odd_only_features(n):
    original_n = n
    bl = n.bit_length()
    hw = bin(n).count('1')
    tz = (n & -n).bit_length() - 1 if n > 0 else 0
    tmp = n
    lr = 0
    while tmp:
        tmp &= (tmp << 1)
        lr += 1

    m3 = n % 3; m9 = n % 9; m27 = n % 27
    m4 = n & 3; m8 = n & 7; m16 = n & 15; m32 = n & 31
    y0 = 3 * n + 1
    v2_3n1 = (y0 & -y0).bit_length() - 1

    x = n
    if n % 2 == 0 and n > 0:
        x >>= tz
    odd_start = x

    max_alt_bl = x.bit_length()
    steps = 0
    coal_anchor = x if x < ANCHOR_THRESHOLD else 0
    coal_depth = 0 if x < ANCHOR_THRESHOLD else -1

    while x != 1:
        if steps >= MAX_ORBIT_STEPS:
            break
        y = 3 * x + 1
        v = (y & -y).bit_length() - 1
        x = y >> v
        steps += 1
        xbl = x.bit_length()
        if xbl > max_alt_bl:
            max_alt_bl = xbl
        if coal_anchor == 0 and x < ANCHOR_THRESHOLD:
            coal_anchor = x
            coal_depth = steps

    if coal_anchor == 0:
        coal_anchor = 1
        coal_depth = steps

    return {
        'n_str': str(original_n),
        'bit_length': bl,
        'log2_n': math.log2(original_n),
        'hamming_weight': hw,
        'trailing_zeros': tz,
        'longest_run_ones': lr,
        'mod_3': m3, 'mod_9': m9, 'mod_27': m27,
        'mod_4': m4, 'mod_8': m8, 'mod_16': m16, 'mod_32': m32,
        'v2_3n_plus_1': v2_3n1,
        'odd_start_str': str(odd_start),
        'stopping_time': steps,
        'max_altitude_log2': max_alt_bl,
        'coalescence_anchor': coal_anchor,
        'coalescence_depth': coal_depth,
    }

# Read task from stdin
task = pickle.loads(sys.stdin.buffer.read())
numbers = task['numbers']
residues = task['residues']

results = []
for n, r in zip(numbers, residues):
    feat = odd_only_features(n)
    feat['residue_mod8'] = r
    results.append(feat)

sys.stdout.buffer.write(pickle.dumps(results))
'''


def run_micro_batch(numbers, residues):
    """Run a micro-batch of orbit computations in a fresh subprocess."""
    task = {'numbers': numbers, 'residues': residues}
    task_bytes = pickle.dumps(task)

    proc = subprocess.run(
        [sys.executable, '-c', WORKER_CODE],
        input=task_bytes,
        capture_output=True,
        timeout=600,  # 10 min timeout per batch
    )
    if proc.returncode != 0:
        print(f"  Worker error: {proc.stderr.decode()[:500]}", flush=True)
        return []

    return pickle.loads(proc.stdout)


def generate_shard(bl):
    """Generate all samples for one bit-length using micro-batched subprocesses."""
    rng = np.random.RandomState(SEED + bl)
    n_samples = samples_for_bl(bl)
    samples_per_residue = n_samples // RESIDUE_MOD

    lo = 2 ** (bl - 1)
    hi = 2 ** bl - 1

    # Collect all numbers to process
    all_numbers = []
    all_residues = []
    for residue in range(RESIDUE_MOD):
        first = lo + ((residue - lo % RESIDUE_MOD) % RESIDUE_MOD)
        if first > hi:
            continue
        count = (hi - first) // RESIDUE_MOD + 1
        if count <= samples_per_residue:
            chosen_offsets = np.arange(count)
        elif count > 10_000_000:
            # For huge populations, rejection-sample to avoid O(count) memory
            chosen = set()
            while len(chosen) < samples_per_residue:
                chosen.update(rng.randint(0, count, size=samples_per_residue - len(chosen)).tolist())
            chosen_offsets = np.array(sorted(chosen)[:samples_per_residue])
        else:
            chosen_offsets = rng.choice(count, size=samples_per_residue, replace=False)
        for off in chosen_offsets:
            n = int(first + off * RESIDUE_MOD)
            all_numbers.append(n)
            all_residues.append(residue)

    # Process in micro-batches
    all_samples = []
    total = len(all_numbers)
    for start in range(0, total, MICRO_BATCH):
        end = min(start + MICRO_BATCH, total)
        batch_results = run_micro_batch(all_numbers[start:end], all_residues[start:end])
        all_samples.extend(batch_results)

    return all_samples


def _samples_to_columns(samples):
    return {
        'n_str': [s['n_str'] for s in samples],
        'bit_length': np.array([s['bit_length'] for s in samples], dtype=np.int8),
        'log2_n': np.array([s['log2_n'] for s in samples], dtype=np.float32),
        'hamming_weight': np.array([s['hamming_weight'] for s in samples], dtype=np.int8),
        'trailing_zeros': np.array([s['trailing_zeros'] for s in samples], dtype=np.int8),
        'longest_run_ones': np.array([s['longest_run_ones'] for s in samples], dtype=np.int8),
        'mod_3': np.array([s['mod_3'] for s in samples], dtype=np.int8),
        'mod_9': np.array([s['mod_9'] for s in samples], dtype=np.int8),
        'mod_27': np.array([s['mod_27'] for s in samples], dtype=np.int8),
        'mod_4': np.array([s['mod_4'] for s in samples], dtype=np.int8),
        'mod_8': np.array([s['mod_8'] for s in samples], dtype=np.int8),
        'mod_16': np.array([s['mod_16'] for s in samples], dtype=np.int8),
        'mod_32': np.array([s['mod_32'] for s in samples], dtype=np.int8),
        'v2_3n_plus_1': np.array([s['v2_3n_plus_1'] for s in samples], dtype=np.int8),
        'odd_start_str': [s['odd_start_str'] for s in samples],
        'stopping_time': np.array([s['stopping_time'] for s in samples], dtype=np.int32),
        'max_altitude_log2': np.array([s['max_altitude_log2'] for s in samples], dtype=np.int16),
        'coalescence_anchor': np.array([s['coalescence_anchor'] for s in samples], dtype=np.int16),
        'coalescence_depth': np.array([s['coalescence_depth'] for s in samples], dtype=np.int16),
        'residue_mod8': np.array([s['residue_mod8'] for s in samples], dtype=np.int8),
    }


def main():
    shard_dir = OUTPUT_DIR / '_shards'
    shard_dir.mkdir(parents=True, exist_ok=True)

    existing = set()
    for p in shard_dir.glob('bl_*.parquet'):
        bl = int(p.stem.split('_')[1])
        existing.add(bl)

    missing = [bl for bl in range(BL_MIN, BL_MAX + 1) if bl not in existing]
    print(f"Existing shards: {sorted(existing)}", flush=True)
    print(f"Missing shards:  {missing}", flush=True)

    if missing:
        print(f"\nGenerating {len(missing)} missing shards (micro-batched, {MICRO_BATCH} per subprocess)...", flush=True)
        t0 = time.time()

        for bl in missing:
            t1 = time.time()
            n_samples = samples_for_bl(bl)
            print(f"  bl={bl}: generating {n_samples} samples...", end='', flush=True)

            samples = generate_shard(bl)

            shard_table = pa.table(_samples_to_columns(samples))
            shard_path = shard_dir / f'bl_{bl}.parquet'
            pq.write_table(shard_table, shard_path, compression='snappy')

            elapsed = time.time() - t1
            print(f" done ({len(samples)} samples, {elapsed:.1f}s)", flush=True)
            del samples, shard_table

        print(f"\nAll shards generated in {time.time() - t0:.1f}s", flush=True)

    # Combine all shards
    print("\nCombining all shards...", flush=True)
    shard_paths = sorted(shard_dir.glob('bl_*.parquet'))
    tables = [pq.read_table(p) for p in shard_paths]
    # Unify schema: promote stopping_time to int32 (new shards use int32, old use int16)
    target_schema = tables[-1].schema  # newest shard has int32 stopping_time
    unified = []
    for t in tables:
        if t.schema != target_schema:
            t = t.cast(target_schema)
        unified.append(t)
    table = pa.concat_tables(unified)

    out_path = OUTPUT_DIR / 'ood_samples.parquet'
    pq.write_table(table, out_path, compression='snappy')
    fsize = out_path.stat().st_size
    print(f"Saved to {out_path} ({fsize / 1e6:.1f} MB, {len(table)} rows)", flush=True)

    # Statistics
    print("\n─── OOD Sample Statistics ───", flush=True)
    st = table.column('stopping_time').to_numpy()
    ma = table.column('max_altitude_log2').to_numpy()
    ca = table.column('coalescence_anchor').to_numpy()
    cd = table.column('coalescence_depth').to_numpy()
    bl_arr = table.column('bit_length').to_numpy()
    n_total = len(table)

    print(f"  Total samples: {n_total:,}")
    print(f"  Stopping time: min={st.min()}, max={st.max()}, mean={st.mean():.1f}")
    print(f"  Max alt log2:  min={ma.min()}, max={ma.max()}, mean={ma.mean():.1f}")
    print(f"  Coal. depth:   min={cd.min()}, max={cd.max()}, mean={cd.mean():.1f}")

    anchor_counts = Counter(ca.tolist())
    print(f"  Unique anchors: {len(anchor_counts)}")
    print(f"  Top 5 anchors:")
    for a, c in sorted(anchor_counts.items(), key=lambda x: -x[1])[:5]:
        print(f"    anchor={a}: {c:,} ({c / n_total * 100:.2f}%)")

    print(f"\n  Per-bit-length summary:")
    print(f"  {'BL':>4s} {'Count':>7s} {'Mean Stop':>10s} {'Mean Depth':>11s} {'Mean Alt':>9s}")
    for bl in range(BL_MIN, BL_MAX + 1):
        mask = bl_arr == bl
        n_bl = mask.sum()
        if n_bl == 0:
            continue
        print(f"  {bl:4d} {n_bl:7d} {st[mask].mean():10.1f} "
              f"{cd[mask].mean():11.1f} {ma[mask].mean():9.1f}")

    # Save results
    scheme = {
        'name': 'Pre-registered stratified OOD sample',
        'description': (
            'Log-uniform sampling over bit-length buckets from 2^23 to 2^40, '
            'with fixed residue stratification (mod 8) within each bucket. '
            'Fixed seed and fixed sample count per bucket. '
            'Adaptive sample counts: 5000 for BL 24-33, 1000 for BL 34-35, '
            '500 for BL 36-37, 200 for BL 38-40.'
        ),
        'bit_length_range': [BL_MIN, BL_MAX],
        'samples_per_bit_length': {str(bl): samples_for_bl(bl) for bl in range(BL_MIN, BL_MAX + 1)},
        'residue_mod': RESIDUE_MOD,
        'total_bit_lengths': BL_MAX - BL_MIN + 1,
        'seed': SEED,
        'language': 'pre-registered stratified (NOT targeted)',
        'actual_total_samples': n_total,
        'statistics': {
            'stopping_time': {'min': int(st.min()), 'max': int(st.max()),
                              'mean': round(float(st.mean()), 1)},
            'max_altitude_log2': {'min': int(ma.min()), 'max': int(ma.max()),
                                  'mean': round(float(ma.mean()), 1)},
            'coalescence_depth': {'min': int(cd.min()), 'max': int(cd.max()),
                                  'mean': round(float(cd.mean()), 1)},
            'unique_anchors': len(anchor_counts),
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(scheme, f, indent=2)
    print(f"\nSaved scheme to {RESULTS_PATH}")

    # Scheme doc
    scheme_doc_path = OUTPUT_DIR / 'SCHEME.md'
    with open(scheme_doc_path, 'w') as f:
        f.write("# Pre-Registered Stratified OOD Sampling Scheme\n\n")
        f.write("## Design (locked before any model training)\n\n")
        f.write(f"- **Range:** bit-lengths {BL_MIN} to {BL_MAX} "
                f"(~10^{math.log10(2**(BL_MIN-1)):.1f} to ~10^{math.log10(2**BL_MAX):.1f})\n")
        f.write(f"- **Samples per bit-length:** adaptive (5000 for BL 24-33, "
                f"1000 for BL 34-35, 500 for BL 36-37, 200 for BL 38-40)\n")
        f.write(f"- **Residue stratification:** mod {RESIDUE_MOD}\n")
        f.write(f"- **Seed:** {SEED}\n")
        f.write(f"- **Total samples:** {n_total:,}\n\n")
        f.write("## Rationale\n\n")
        f.write("- Log-uniform over bit-length ensures representation across scales\n")
        f.write("- Residue stratification prevents arithmetic bias\n")
        f.write("- Fixed seed + fixed count = fully reproducible, no cherry-picking\n")
        f.write("- Adaptive counts for large BL due to computational cost of big-integer orbits\n")
        f.write("- Scheme designed and locked before any model is trained\n")
    print(f"Saved scheme doc to {scheme_doc_path}")

    # Clean up shards
    print("\nCleaning up shards...", flush=True)
    for p in shard_paths:
        p.unlink()
    shard_dir.rmdir()
    print("Done!")


if __name__ == '__main__':
    main()
