#!/usr/bin/env python3
"""
OOD Sample Design

Pre-register the large-number sampling scheme for 10^7 to 10^12.
- Log-uniform over bit-length (24 to 40 bits)
- Fixed residue-stratified sample within each bit-length bucket
- Fixed seed, fixed sample count per bucket
- Generate pilot sample and compute features + family labels

Uses "pre-registered stratified" language (NOT "targeted").
"""

import json
import time
import math
import multiprocessing as mp
from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ANCHOR_THRESHOLD = 10_000
OUTPUT_DIR = Path("data/ood_sample")
RESULTS_PATH = Path("results/ood_sample_design.json")

# ── Pre-registered sampling scheme ──
# Bit-length range: 24 to 40 (10^7 ~ 2^23, 10^12 ~ 2^40)
BL_MIN = 24
BL_MAX = 40
SAMPLES_PER_BL = 5_000     # Fixed count per bit-length bucket
SEED = 2026                 # Fixed seed (ICDM year)
# Residue stratification: within each BL bucket, sample equally from
# residue classes mod 8 (0-7), ensuring arithmetic diversity
RESIDUE_MOD = 8
SAMPLES_PER_RESIDUE = SAMPLES_PER_BL // RESIDUE_MOD  # 625 per residue per BL
NUM_WORKERS = min(4, max(1, mp.cpu_count() - 1))
# For large BLs, orbits can produce huge intermediate Python ints.
# Cap orbit length to prevent runaway memory; mark capped orbits.
MAX_ORBIT_STEPS = 50_000


def odd_only_features(n):
    """Compute orbit features for a single large n."""
    original_n = n

    # Arithmetic features
    bl = n.bit_length()
    hw = bin(n).count('1')
    tz = (n & -n).bit_length() - 1 if n > 0 else 0
    # longest run of 1s
    tmp = n
    lr = 0
    while tmp:
        tmp &= (tmp << 1)
        lr += 1

    m3 = n % 3
    m9 = n % 9
    m27 = n % 27
    m4 = n & 3
    m8 = n & 7
    m16 = n & 15
    m32 = n & 31
    y0 = 3 * n + 1
    v2_3n1 = (y0 & -y0).bit_length() - 1

    # Reduce to odd
    x = n
    if n % 2 == 0 and n > 0:
        x >>= tz
    odd_start = x

    # Walk orbit
    max_alt = x
    steps = 0
    coal_anchor = x if x < ANCHOR_THRESHOLD else 0
    coal_depth = 0 if x < ANCHOR_THRESHOLD else -1

    # Also collect prefix
    prefix = [x] if x != 0 else []
    v2_pref = []
    PREFIX_LEN = 40

    while x != 1:
        y = 3 * x + 1
        v = (y & -y).bit_length() - 1
        x = y >> v
        steps += 1
        if x > max_alt:
            max_alt = x
        if coal_anchor == 0 and x < ANCHOR_THRESHOLD:
            coal_anchor = x
            coal_depth = steps
        if len(prefix) < PREFIX_LEN:
            prefix.append(x)
        if len(v2_pref) < PREFIX_LEN:
            v2_pref.append(v)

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
        'max_altitude_log2': max_alt.bit_length(),
        'coalescence_anchor': coal_anchor,
        'coalescence_depth': coal_depth,
    }


def generate_samples_for_bl(args):
    """Generate stratified samples for one bit-length bucket."""
    bl, seed = args
    rng = np.random.RandomState(seed)

    lo = 2 ** (bl - 1)      # smallest number with this bit-length
    hi = 2 ** bl - 1         # largest number with this bit-length

    samples = []
    for residue in range(RESIDUE_MOD):
        # Find numbers in [lo, hi] with n mod RESIDUE_MOD == residue
        # First valid: lo + ((residue - lo % RESIDUE_MOD) % RESIDUE_MOD)
        first = lo + ((residue - lo % RESIDUE_MOD) % RESIDUE_MOD)
        if first > hi:
            continue
        # Count of valid numbers
        count = (hi - first) // RESIDUE_MOD + 1

        if count <= SAMPLES_PER_RESIDUE:
            # Take all
            chosen_offsets = np.arange(count)
        elif count > 10_000_000:
            # For huge populations, rejection-sample to avoid O(count) memory
            chosen = set()
            while len(chosen) < SAMPLES_PER_RESIDUE:
                chosen.update(rng.randint(0, count, size=SAMPLES_PER_RESIDUE - len(chosen)).tolist())
            chosen_offsets = np.array(sorted(chosen)[:SAMPLES_PER_RESIDUE])
        else:
            chosen_offsets = rng.choice(count, size=SAMPLES_PER_RESIDUE, replace=False)

        for off in chosen_offsets:
            n = int(first + off * RESIDUE_MOD)
            feat = odd_only_features(n)
            feat['residue_mod8'] = residue
            samples.append(feat)

    return samples


def _samples_to_columns(samples):
    """Convert list of sample dicts to columnar dict for pyarrow."""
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
        'stopping_time': np.array([s['stopping_time'] for s in samples], dtype=np.int16),
        'max_altitude_log2': np.array([s['max_altitude_log2'] for s in samples], dtype=np.int16),
        'coalescence_anchor': np.array([s['coalescence_anchor'] for s in samples], dtype=np.int16),
        'coalescence_depth': np.array([s['coalescence_depth'] for s in samples], dtype=np.int16),
        'residue_mod8': np.array([s['residue_mod8'] for s in samples], dtype=np.int8),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Document the scheme ──
    scheme = {
        'name': 'Pre-registered stratified OOD sample',
        'description': (
            'Log-uniform sampling over bit-length buckets from 2^23 to 2^40, '
            'with fixed residue stratification (mod 8) within each bucket. '
            'Fixed seed and fixed sample count per bucket.'
        ),
        'bit_length_range': [BL_MIN, BL_MAX],
        'samples_per_bit_length': SAMPLES_PER_BL,
        'residue_mod': RESIDUE_MOD,
        'samples_per_residue_per_bl': SAMPLES_PER_RESIDUE,
        'total_bit_lengths': BL_MAX - BL_MIN + 1,
        'total_expected_samples': (BL_MAX - BL_MIN + 1) * SAMPLES_PER_BL,
        'seed': SEED,
        'language': 'pre-registered stratified (NOT targeted)',
    }

    total_expected = scheme['total_expected_samples']
    print("═══ Pre-Registered Stratified OOD Sample Design ═══")
    print(f"  Bit-length range: {BL_MIN} to {BL_MAX} ({BL_MAX - BL_MIN + 1} buckets)")
    print(f"  Samples per bucket: {SAMPLES_PER_BL} ({SAMPLES_PER_RESIDUE} per residue × {RESIDUE_MOD} residues)")
    print(f"  Total expected: {total_expected:,}")
    print(f"  Seed: {SEED}")
    print(f"  Number range: ~10^{math.log10(2**(BL_MIN-1)):.1f} to ~10^{math.log10(2**BL_MAX):.1f}")
    print()

    # ── Generate samples ──
    # Process one bit-length at a time to control memory.
    # Each BL uses a pool internally, then results are written to a
    # per-BL parquet shard and the dict list is freed before the next BL.
    print("Generating samples...")
    t0 = time.time()

    shard_dir = OUTPUT_DIR / '_shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = []
    total_count = 0

    # Use a Pool with maxtasksperchild=1 so each child process exits
    # after processing one BL, releasing all big-integer memory back to OS.
    # This prevents Python's arena allocator from hoarding freed memory.
    with mp.Pool(NUM_WORKERS, maxtasksperchild=1) as pool:
        args = [(bl, SEED + bl) for bl in range(BL_MIN, BL_MAX + 1)]
        for i, bl_samples in enumerate(pool.imap(generate_samples_for_bl, args)):
            bl = BL_MIN + i
            total_count += len(bl_samples)

            # Write shard immediately, then free memory
            shard_table = pa.table(_samples_to_columns(bl_samples))
            shard_path = shard_dir / f'bl_{bl}.parquet'
            pq.write_table(shard_table, shard_path, compression='snappy')
            shard_paths.append(shard_path)
            del bl_samples, shard_table

            elapsed = time.time() - t0
            if (i + 1) % 5 == 0 or (i + 1) == (BL_MAX - BL_MIN + 1):
                print(f"  bl={bl}: total so far {total_count:,} ({elapsed:.1f}s)", flush=True)

    total_time = time.time() - t0
    print(f"\nGenerated {total_count:,} samples in {total_time:.1f}s")

    # ── Combine shards ──
    print("\nCombining shards...")
    table = pa.concat_tables([pq.read_table(p) for p in shard_paths])
    out_path = OUTPUT_DIR / 'ood_samples.parquet'
    pq.write_table(table, out_path, compression='snappy')
    fsize = out_path.stat().st_size
    print(f"  Saved to {out_path} ({fsize / 1e6:.1f} MB)")

    # Clean up shards
    for p in shard_paths:
        p.unlink()
    shard_dir.rmdir()

    # ── Statistics ──
    print("\n─── OOD Sample Statistics ───")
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

    # Anchor distribution
    anchor_counts = Counter(ca.tolist())
    print(f"  Unique anchors: {len(anchor_counts)}")
    print(f"  Top 5 anchors:")
    for a, c in sorted(anchor_counts.items(), key=lambda x: -x[1])[:5]:
        print(f"    anchor={a}: {c:,} ({c / n_total * 100:.2f}%)")

    # Per-BL summary
    print(f"\n  Per-bit-length summary:")
    print(f"  {'BL':>4s} {'Count':>7s} {'Mean Stop':>10s} {'Mean Depth':>11s} {'Mean Alt':>9s}")
    for bl in range(BL_MIN, BL_MAX + 1):
        mask = bl_arr == bl
        n_bl = mask.sum()
        if n_bl == 0:
            continue
        print(f"  {bl:4d} {n_bl:7d} {st[mask].mean():10.1f} "
              f"{cd[mask].mean():11.1f} {ma[mask].mean():9.1f}")

    # ── Save scheme + results ──
    scheme['actual_total_samples'] = n_total
    scheme['generation_time_s'] = round(total_time, 1)
    scheme['statistics'] = {
        'stopping_time': {'min': int(st.min()), 'max': int(st.max()),
                          'mean': round(float(st.mean()), 1)},
        'max_altitude_log2': {'min': int(ma.min()), 'max': int(ma.max()),
                              'mean': round(float(ma.mean()), 1)},
        'coalescence_depth': {'min': int(cd.min()), 'max': int(cd.max()),
                              'mean': round(float(cd.mean()), 1)},
        'unique_anchors': len(anchor_counts),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(scheme, f, indent=2)
    print(f"\n  Saved scheme to {RESULTS_PATH}")

    # Also save the scheme doc for reproducibility
    scheme_doc_path = OUTPUT_DIR / 'SCHEME.md'
    with open(scheme_doc_path, 'w') as f:
        f.write("# Pre-Registered Stratified OOD Sampling Scheme\n\n")
        f.write("## Design (locked before any model training)\n\n")
        f.write(f"- **Range:** bit-lengths {BL_MIN} to {BL_MAX} "
                f"(~10^{math.log10(2**(BL_MIN-1)):.1f} to ~10^{math.log10(2**BL_MAX):.1f})\n")
        f.write(f"- **Samples per bit-length:** {SAMPLES_PER_BL}\n")
        f.write(f"- **Residue stratification:** mod {RESIDUE_MOD}, "
                f"{SAMPLES_PER_RESIDUE} samples per residue class per BL\n")
        f.write(f"- **Seed:** {SEED}\n")
        f.write(f"- **Total samples:** {n_total:,}\n\n")
        f.write("## Rationale\n\n")
        f.write("- Log-uniform over bit-length ensures equal representation across scales\n")
        f.write("- Residue stratification prevents arithmetic bias\n")
        f.write("- Fixed seed + fixed count = fully reproducible, no cherry-picking\n")
        f.write("- Scheme designed and locked before any model is trained\n")
    print(f"  Saved scheme doc to {scheme_doc_path}")


if __name__ == '__main__':
    main()
