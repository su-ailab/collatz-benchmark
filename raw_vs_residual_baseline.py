#!/usr/bin/env python3
"""
Verification experiment for the residual-target motivation (paper Sec 4.5).

The paper claims raw stopping_time / max_altitude_log2 are "trivially dominated
by scale" (R^2>0.95 vs bit-length) and that a bit-length-only baseline reaches
F1>0.90 on RAW (non-residualized) decile targets, versus ~0.05 on residual deciles.

residual_targets.json shows per-sample raw-vs-bit-length R^2 = 0.020 (ST), 0.330 (MA),
which contradicts ">0.95". This script computes the full, honest picture so the
paper text can be corrected to match reality:

  1. Per-sample R^2 of raw target ~ bit_length (linear)         [confirm 0.02 / 0.33]
  2. R^2 of per-bit-length MEAN target ~ bit_length             [charitable hypothesis]
  3. Bit-length-only LogReg macro-F1 on RAW deciles             [paper claims >0.90]
  4. Bit-length-only LogReg macro-F1 on RESIDUAL deciles        [paper claims ~0.05]

Method mirrors bitlength_baseline.py: LogisticRegression on [bit_length], random split.
Saves results/residual_motivation_check.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

FEATURES_PATH = Path("data/features_final.parquet")
SPLITS_PATH = Path("data/splits")
OUT = Path("results/residual_motivation_check.json")

RAW_TARGETS = ["stopping_time", "max_altitude_log2"]


def deciles(values):
    """Equal-frequency decile labels 0..9, matching compute_residual_targets.py."""
    bnd = np.percentile(values, np.arange(10, 100, 10))
    return np.digitize(values, bnd)


def bitlen_only_f1(X_tr, y_tr, X_te, y_te):
    clf = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    yp = clf.predict(X_te)
    return round(float(f1_score(y_te, yp, average="macro")), 4), round(float(accuracy_score(y_te, yp)), 4)


def main():
    t0 = time.time()
    df = pq.read_table(FEATURES_PATH).to_pandas()
    print(f"Loaded {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
    print("columns:", [c for c in df.columns if 'stop' in c or 'alt' in c or c == 'bit_length'], flush=True)

    splits = np.load(SPLITS_PATH / "random.npz")
    tr, te = splits["train"], splits["test"]
    bl = df["bit_length"].values.astype(np.float64)

    results = {}
    for tgt in RAW_TARGETS:
        print(f"\n=== {tgt} ===", flush=True)
        raw = df[tgt].values.astype(np.float64)

        # 1. per-sample R^2 raw ~ bit_length
        reg = LinearRegression().fit(bl.reshape(-1, 1), raw)
        r2_sample = float(reg.score(bl.reshape(-1, 1), raw))

        # 2. per-bit-length MEAN R^2
        means = df.groupby("bit_length")[tgt].mean()
        bl_u = means.index.values.astype(np.float64)
        mean_v = means.values.astype(np.float64)
        reg_m = LinearRegression().fit(bl_u.reshape(-1, 1), mean_v)
        r2_mean = float(reg_m.score(bl_u.reshape(-1, 1), mean_v))

        # 3. bit-length-only F1 on RAW deciles
        raw_dec = deciles(raw)
        f1_raw, acc_raw = bitlen_only_f1(bl[tr].reshape(-1, 1), raw_dec[tr],
                                         bl[te].reshape(-1, 1), raw_dec[te])

        # 4. bit-length-only F1 on RESIDUAL deciles (verify existing claim)
        rescol = f"{tgt}_residual_decile"
        res_dec = df[rescol].values
        f1_res, acc_res = bitlen_only_f1(bl[tr].reshape(-1, 1), res_dec[tr],
                                         bl[te].reshape(-1, 1), res_dec[te])

        results[tgt] = {
            "r2_persample_raw_vs_bitlength": round(r2_sample, 4),
            "r2_perbitlength_mean_vs_bitlength": round(r2_mean, 4),
            "bitlen_only_f1_RAW_deciles": f1_raw,
            "bitlen_only_acc_RAW_deciles": acc_raw,
            "bitlen_only_f1_RESIDUAL_deciles": f1_res,
            "bitlen_only_acc_RESIDUAL_deciles": acc_res,
        }
        for k, v in results[tgt].items():
            print(f"  {k}: {v}", flush=True)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT}", flush=True)


if __name__ == "__main__":
    main()
