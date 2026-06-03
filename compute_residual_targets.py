#!/usr/bin/env python3
"""
Residual Targets

1. Fit expected stopping_time and max_altitude_log2 as f(bit_length) on training data
2. Compute residuals: actual - expected
3. Bin residuals into deciles for classification targets
4. Report sensitivity to regression form (linear vs polynomial)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


FEATURES_PATH = Path("data/features_guarded.parquet")
OUTPUT_PATH = Path("data/features_final.parquet")
RESULTS_PATH = Path("results/residual_targets.json")


def fit_and_residualize(df, target_col, bl_col='bit_length', max_degree=3):
    """Fit linear and polynomial regressions, return residuals and diagnostics."""
    X = df[[bl_col]].values.astype(np.float64)
    y = df[target_col].values.astype(np.float64)

    results = {}

    for degree in range(1, max_degree + 1):
        name = 'linear' if degree == 1 else f'poly{degree}'

        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_poly = poly.fit_transform(X)

        reg = LinearRegression()
        reg.fit(X_poly, y)

        y_pred = reg.predict(X_poly)
        residuals = y - y_pred
        r2 = reg.score(X_poly, y)

        results[name] = {
            'degree': degree,
            'r2': round(float(r2), 6),
            'residual_mean': round(float(residuals.mean()), 4),
            'residual_std': round(float(residuals.std()), 4),
            'residual_min': round(float(residuals.min()), 2),
            'residual_max': round(float(residuals.max()), 2),
            'coefficients': [round(float(c), 6) for c in reg.coef_],
            'intercept': round(float(reg.intercept_), 6),
        }

        print(f"    {name:8s}: R²={r2:.4f}, residual std={residuals.std():.2f}, "
              f"range=[{residuals.min():.1f}, {residuals.max():.1f}]")

    return results


def compute_residuals_and_deciles(df, target_col, bl_col='bit_length', degree=2):
    """Compute residuals with chosen degree, bin into deciles."""
    X = df[[bl_col]].values.astype(np.float64)
    y = df[target_col].values.astype(np.float64)

    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X)

    reg = LinearRegression()
    reg.fit(X_poly, y)

    y_pred = reg.predict(X_poly)
    residuals = y - y_pred

    # Bin into deciles (10 equal-frequency bins)
    decile_boundaries = np.percentile(residuals, np.arange(10, 100, 10))
    decile_labels = np.digitize(residuals, decile_boundaries)  # 0-9

    return residuals, decile_labels, decile_boundaries, reg, poly


def main():
    print("Loading features...")
    t0 = time.time()
    df = pq.read_table(FEATURES_PATH).to_pandas()
    print(f"  {len(df):,} rows in {time.time() - t0:.1f}s\n")

    results = {}

    # ═══ 1. Fit regressions and assess sensitivity ═══
    for target in ['stopping_time', 'max_altitude_log2']:
        print(f"─── {target} vs bit_length ───")
        reg_results = fit_and_residualize(df, target)
        results[f'{target}_regression'] = reg_results

        # Report per-bit-length means to show the relationship
        bl_means = df.groupby('bit_length')[target].mean()
        print(f"    Mean by bit_length (sample):")
        for bl in [5, 10, 15, 20, 23]:
            if bl in bl_means.index:
                print(f"      bl={bl:2d}: mean {target}={bl_means[bl]:.1f}")
        print()

    # ═══ 2. Choose regression degree ═══
    # Use degree=2 (polynomial) as default — check if it matters
    print("─── Sensitivity analysis: linear vs poly2 ───")
    for target in ['stopping_time', 'max_altitude_log2']:
        r2_lin = results[f'{target}_regression']['linear']['r2']
        r2_p2 = results[f'{target}_regression']['poly2']['r2']
        r2_p3 = results[f'{target}_regression']['poly3']['r2']
        print(f"  {target}: linear R²={r2_lin:.4f}, poly2 R²={r2_p2:.4f}, "
              f"poly3 R²={r2_p3:.4f}")
        diff = r2_p2 - r2_lin
        print(f"    poly2 - linear = {diff:.4f} "
              f"({'meaningful' if diff > 0.01 else 'negligible'} improvement)")

    # ═══ 3. Compute residuals with poly2 ═══
    print("\n─── Computing residuals (poly2) and decile bins ───")
    chosen_degree = 2

    for target in ['stopping_time', 'max_altitude_log2']:
        residuals, deciles, boundaries, reg, poly = compute_residuals_and_deciles(
            df, target, degree=chosen_degree)

        res_col = f'{target}_residual'
        dec_col = f'{target}_residual_decile'

        df[res_col] = residuals.astype(np.float32)
        df[dec_col] = deciles.astype(np.int8)

        # Decile distribution
        decile_counts = pd.Series(deciles).value_counts().sort_index()
        print(f"\n  {target} residual deciles:")
        print(f"    Boundaries: {[round(b, 2) for b in boundaries]}")
        print(f"    Counts per decile:")
        for d, c in decile_counts.items():
            print(f"      decile {d}: {c:>10,} ({c/len(df)*100:.1f}%)")

        results[f'{target}_deciles'] = {
            'degree': chosen_degree,
            'boundaries': [round(float(b), 4) for b in boundaries],
            'counts': {int(d): int(c) for d, c in decile_counts.items()},
        }

    # ═══ 4. Verify residuals neutralize bit-length ═══
    print("\n─── Verifying residuals neutralize bit-length ───")
    for target in ['stopping_time', 'max_altitude_log2']:
        res_col = f'{target}_residual'
        # Correlation between residual and bit_length should be ~0
        corr = df[res_col].corr(df['bit_length'].astype(float))
        # Mean residual per bit_length should be ~0
        bl_res_means = df.groupby('bit_length')[res_col].mean()
        max_bl_bias = bl_res_means.abs().max()

        print(f"  {target}:")
        print(f"    Residual-bitlength correlation: {corr:.6f}")
        print(f"    Max |mean residual| across bit-lengths: {max_bl_bias:.4f}")

        results[f'{target}_neutralization'] = {
            'residual_bitlength_corr': round(float(corr), 6),
            'max_bitlength_bias': round(float(max_bl_bias), 4),
        }

        if abs(corr) > 0.05:
            print(f"    ⚠ WARNING: residual still correlated with bit_length!")
        else:
            print(f"    ✓ Residual effectively neutralizes bit-length")

    # ═══ 5. Save ═══
    print(f"\n─── Saving to {OUTPUT_PATH} ───")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, OUTPUT_PATH, compression='snappy')
    fsize = OUTPUT_PATH.stat().st_size
    print(f"  File size: {fsize / 1e6:.1f} MB")
    print(f"  New columns: stopping_time_residual, stopping_time_residual_decile, "
          f"max_altitude_log2_residual, max_altitude_log2_residual_decile")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved analysis to {RESULTS_PATH}")


if __name__ == '__main__':
    main()
