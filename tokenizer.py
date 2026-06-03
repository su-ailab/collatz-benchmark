#!/usr/bin/env python3
"""
Tokenizer for prefix transformer.

Each position in the sequence gets a multi-feature token:
- log2(orbit_value): continuous, captures scale
- orbit_value mod 8: discrete (0-7), captures local structure
- v2 exponent: discrete (0-18), captures halving dynamics
- bit_length of orbit_value: discrete, captures scale
- hamming_weight / bit_length: continuous, captures density

The transformer sees a sequence of L tokens, where each token
is a small feature vector rather than a single vocabulary ID.
This avoids the impossible vocabulary problem (orbit values span 1 to ~10^30).
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

# Tokenizer config
CONFIG = {
    'max_prefix_length': 40,  # max steps stored in data
    'prefix_lengths': [5, 10, 20, 40],  # ablation lengths
    'default_prefix_length': 20,
    'features_per_token': 5,
    'feature_names': ['log2_orbit', 'mod8', 'v2_exp', 'bit_length', 'hamming_density'],
    'pad_value': 0.0,
    'v2_max': 20,  # clip v2 exponents
}


def tokenize_single(orbit_prefix, v2_prefix, prefix_length=20):
    """
    Convert orbit prefix + v2 prefix into token features.

    Args:
        orbit_prefix: array of shape (max_len,) - odd orbit values, 0-padded
        v2_prefix: array of shape (max_len,) - v2 exponents, 0-padded
        prefix_length: how many steps to use

    Returns:
        tokens: array of shape (prefix_length, 5) - feature vectors
        mask: array of shape (prefix_length,) - 1 for real tokens, 0 for padding
    """
    L = min(prefix_length, len(orbit_prefix))
    tokens = np.zeros((prefix_length, CONFIG['features_per_token']), dtype=np.float32)
    mask = np.zeros(prefix_length, dtype=np.float32)

    for i in range(L):
        val = int(orbit_prefix[i])
        v2 = int(v2_prefix[i])

        if val <= 0:
            break  # reached padding

        mask[i] = 1.0

        # Feature 0: log2(orbit_value), normalized
        tokens[i, 0] = np.log2(val) if val > 0 else 0.0

        # Feature 1: orbit_value mod 8 (one-hot would be better but keep simple)
        tokens[i, 1] = float(val % 8) / 7.0  # normalize to [0, 1]

        # Feature 2: v2 exponent, normalized
        tokens[i, 2] = min(v2, CONFIG['v2_max']) / CONFIG['v2_max']

        # Feature 3: bit_length of orbit value
        tokens[i, 3] = float(val.bit_length()) / 40.0  # normalize by max expected

        # Feature 4: hamming weight / bit_length (density of 1s)
        bl = val.bit_length()
        hw = bin(val).count('1')
        tokens[i, 4] = hw / bl if bl > 0 else 0.0

    return tokens, mask


def tokenize_batch_from_df(df, prefix_length=20):
    """
    Tokenize a batch from orbit DataFrame.

    Args:
        df: DataFrame with orbit_prefix_0..39 and v2_prefix_0..39 columns
        prefix_length: how many steps to use

    Returns:
        tokens: array of shape (N, prefix_length, 5)
        masks: array of shape (N, prefix_length)
    """
    N = len(df)
    L = min(prefix_length, CONFIG['max_prefix_length'])

    tokens = np.zeros((N, L, CONFIG['features_per_token']), dtype=np.float32)
    masks = np.zeros((N, L), dtype=np.float32)

    # Extract orbit and v2 arrays
    orbit_cols = [f'orbit_prefix_{i}' for i in range(L)]
    v2_cols = [f'v2_prefix_{i}' for i in range(L)]

    orbits = df[orbit_cols].values  # (N, L)
    v2s = df[v2_cols].values  # (N, L)

    # Vectorized computation
    valid = orbits > 0
    masks = valid.astype(np.float32)

    # log2(orbit_value)
    safe_orbits = np.where(valid, orbits, 1)  # avoid log2(0)
    tokens[:, :, 0] = np.where(valid, np.log2(safe_orbits.astype(np.float64)), 0.0)

    # mod 8, normalized
    tokens[:, :, 1] = np.where(valid, (orbits % 8) / 7.0, 0.0)

    # v2 exponent, normalized
    tokens[:, :, 2] = np.where(valid, np.minimum(v2s, CONFIG['v2_max']) / CONFIG['v2_max'], 0.0)

    # bit_length (vectorized via log2)
    tokens[:, :, 3] = np.where(valid, np.floor(np.log2(safe_orbits.astype(np.float64))) + 1, 0.0) / 40.0

    # hamming density: need to compute hamming weight
    # Vectorized hamming weight using bit manipulation
    hw = np.zeros_like(orbits, dtype=np.float32)
    temp = orbits.copy().astype(np.int64)
    while temp.any():
        hw += (temp & 1).astype(np.float32)
        temp >>= 1
    bl = np.where(valid, np.floor(np.log2(safe_orbits.astype(np.float64))) + 1, 1.0)
    tokens[:, :, 4] = np.where(valid, hw / bl, 0.0)

    return tokens.astype(np.float32), masks.astype(np.float32)


def save_config():
    """Save tokenizer config for reproducibility."""
    out_path = Path("data/tokenizer_config.json")
    with open(out_path, 'w') as f:
        json.dump(CONFIG, f, indent=2)
    print(f"Saved tokenizer config to {out_path}")


if __name__ == '__main__':
    import time

    save_config()

    # Test on first chunk
    print("Testing tokenizer on chunk_0000...", flush=True)
    df = pd.read_parquet('data/orbits/chunk_0000.parquet')

    t0 = time.time()
    tokens, masks = tokenize_batch_from_df(df, prefix_length=20)
    elapsed = time.time() - t0

    print(f"  Shape: tokens={tokens.shape}, masks={masks.shape}")
    print(f"  Time: {elapsed:.2f}s for {len(df):,} samples")
    print(f"  Throughput: {len(df)/elapsed:,.0f} samples/sec")

    # Show example
    idx = 100  # n=101
    print(f"\n  Example: n={df.iloc[idx]['n']}")
    print(f"  Stopping time: {df.iloc[idx]['stopping_time']}")
    seq_len = int(masks[idx].sum())
    print(f"  Sequence length: {seq_len}")
    for i in range(min(seq_len, 8)):
        print(f"    step {i}: log2={tokens[idx,i,0]:.2f}, mod8={tokens[idx,i,1]:.3f}, "
              f"v2={tokens[idx,i,2]:.3f}, bl={tokens[idx,i,3]:.3f}, hw_dens={tokens[idx,i,4]:.3f}")

    # Statistics
    print(f"\n  Token stats:")
    print(f"    log2_orbit: mean={tokens[:,:,0][masks>0].mean():.2f}, std={tokens[:,:,0][masks>0].std():.2f}")
    print(f"    mod8: mean={tokens[:,:,1][masks>0].mean():.3f}")
    print(f"    v2_exp: mean={tokens[:,:,2][masks>0].mean():.3f}, max={tokens[:,:,2][masks>0].max():.3f}")
    print(f"    bit_length: mean={tokens[:,:,3][masks>0].mean():.3f}")
    print(f"    hamming_dens: mean={tokens[:,:,4][masks>0].mean():.3f}")

    # Sequence length distribution
    seq_lengths = masks.sum(axis=1)
    print(f"\n  Sequence lengths: mean={seq_lengths.mean():.1f}, "
          f"median={np.median(seq_lengths):.0f}, max={seq_lengths.max():.0f}")
    print(f"  At max (20): {(seq_lengths == 20).sum():,} / {len(df):,} = {(seq_lengths==20).mean():.1%}")

    print("\nDone.")
