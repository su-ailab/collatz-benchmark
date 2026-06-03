#!/usr/bin/env python3
"""
W2 full: the rigorous fair tabular baseline (LightGBM on 13 static + 27
order-invariant prefix-summary features) across ALL FOUR splits, matching how the
existing static-feature family baseline (train_xgboost_family.py) is built:
  - random / bitlength / residue : train per-split on that split's train set,
    evaluate on its test set.
  - ood : use the random-split-trained model, evaluate on the OOD sample (orbits
    computed on the fly, since the OOD parquet has no prefixes).

Produces a full Table-1-style row. Saves results/xgboost/tree_on_prefix_all_splits.json.
"""
import json, time
import numpy as np
import pandas as pd
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import f1_score, balanced_accuracy_score

OUT = Path("results/xgboost/tree_on_prefix_all_splits.json")
L = 20
TRAIN_SUB = 1_500_000
TEST_SUB = 500_000
RNG = np.random.RandomState(42)

STATIC = ['bit_length','log2_n','hamming_weight','trailing_zeros','longest_run_ones',
          'mod_4','mod_8','mod_16','mod_32','mod_3','mod_9','mod_27','v2_3n_plus_1']
ORBIT = [f'orbit_prefix_{i}' for i in range(L)]
V2 = [f'v2_prefix_{i}' for i in range(L)]


def summarize_arrays(ovf, v2):
    """ovf: (N,L) float orbit values (nan for invalid); v2: (N,L) float. -> (N,27)."""
    n = len(ovf)
    valid = np.isfinite(ovf) & (ovf > 0)
    logv = np.where(valid, np.log2(np.where(valid, ovf, 1.0)), np.nan)
    mod8 = np.where(valid, ovf % 8, np.nan)
    bl = np.where(valid, np.floor(logv) + 1, np.nan)

    def stats(a):
        last = a[np.arange(n), (np.isfinite(a).sum(1) - 1).clip(0)]
        return np.stack([np.nanmean(a, 1), np.nanstd(a, 1), np.nanmin(a, 1),
                         np.nanmax(a, 1), a[:, 0], np.nan_to_num(last)], 1)

    feats = [stats(logv), stats(mod8), stats(v2.astype(np.float64)), stats(bl)]
    argmin = np.nanargmin(np.where(np.isfinite(logv), logv, np.inf), axis=1).astype(np.float64)
    nvalid = valid.sum(1).astype(np.float64)
    extra = np.stack([np.nanmin(logv, 1), argmin, nvalid], 1)
    X = np.concatenate(feats + [extra], axis=1)
    return np.nan_to_num(X, nan=0.0).astype(np.float32)


def build_indexed(indices, df_static):
    """Features for indices into the 10M chunked orbit parquets."""
    chunk = 100_000
    parts, order = [], []
    for cid in np.unique(indices // chunk):
        m = (indices // chunk) == cid
        gidx = indices[m]; lidx = gidx % chunk
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet", columns=ORBIT + V2)
        sub = cdf.iloc[lidx]
        ov = sub[ORBIT].to_numpy()
        ovf = pd.to_numeric(pd.Series(ov.ravel()), errors='coerce').to_numpy().reshape(ov.shape)
        Xs = summarize_arrays(ovf, sub[V2].to_numpy())
        Xstat = df_static.iloc[gidx][STATIC].to_numpy().astype(np.float32)
        parts.append(np.concatenate([Xstat, Xs], axis=1)); order.append(gidx)
        del cdf, sub
    return np.concatenate(parts), np.concatenate(order)


def odd_orbit_prefix(n, P=L):
    x = n
    while x % 2 == 0 and x > 0:
        x //= 2
    orbit = []
    for _ in range(P):
        if x <= 0 or x == 1:
            orbit.append(x if x > 0 else 0); break
        orbit.append(int(x))
        y = 3 * x + 1;
        while y % 2 == 0:
            y //= 2
        x = y
    while len(orbit) < P:
        orbit.append(0)
    return orbit[:P]


def build_ood(ood, df_static_cols):
    """On-the-fly features for the OOD sample (big ints)."""
    N = len(ood)
    ovf = np.zeros((N, L), dtype=np.float64); v2 = np.zeros((N, L), dtype=np.float64)
    for i, ns in enumerate(ood['n_str'].values):
        orb = odd_orbit_prefix(int(ns), L)
        for j, val in enumerate(orb):
            if val and val > 0:
                ovf[i, j] = float(val)
                y = 3 * val + 1; c = 0
                while y % 2 == 0:
                    y //= 2; c += 1
                v2[i, j] = c
            else:
                ovf[i, j] = np.nan
    Xs = summarize_arrays(ovf, v2)
    Xstat = ood[df_static_cols].to_numpy().astype(np.float32)
    return np.concatenate([Xstat, Xs], axis=1)


def lgbm(num_class):
    return lgb.LGBMClassifier(objective='multiclass', num_class=num_class, max_depth=8,
                              learning_rate=0.1, n_estimators=200, subsample=0.8,
                              colsample_bytree=0.8, min_child_samples=50, random_state=42,
                              verbose=-1, num_threads=8)


def main():
    t0 = time.time()
    df = pd.read_parquet("data/features_final.parquet", columns=STATIC + ['family_guarded'])
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top = sorted(int(x) for x in fam_map['top_k_families']); OTHER = int(fam_map['other_id'])
    label_map = {old: i for i, old in enumerate(top)}
    y_all = np.array([label_map.get(int(v), OTHER) for v in df['family_guarded'].values], dtype=np.int32)
    num_class = len(top) + 1

    def metrics(yt, yp):
        per = f1_score(yt, yp, average=None, labels=list(range(num_class)), zero_division=0)
        return {'macro_f1': round(float(f1_score(yt, yp, average='macro', zero_division=0)), 4),
                'balanced_accuracy': round(float(balanced_accuracy_score(yt, yp)), 4),
                'named_mean_f1': round(float(np.mean(per[[i for i in range(num_class) if i != OTHER]])), 4),
                'other_f1': round(float(per[OTHER]), 4)}

    results = {}
    random_clf = None
    for split in ['random', 'bitlength', 'residue']:
        sp = np.load(f"data/splits/{split}.npz")
        tr, te = sp['train'], sp['test']
        if len(tr) > TRAIN_SUB: tr = tr[RNG.choice(len(tr), TRAIN_SUB, replace=False)]
        if len(te) > TEST_SUB: te = te[RNG.choice(len(te), TEST_SUB, replace=False)]
        print(f"[{split}] build train {len(tr):,} / test {len(te):,}", flush=True)
        Xtr, otr = build_indexed(tr, df); ytr = y_all[otr]
        Xte, ote = build_indexed(te, df); yte = y_all[ote]
        clf = lgbm(num_class); t1 = time.time(); clf.fit(Xtr, ytr)
        print(f"[{split}] trained {time.time()-t1:.0f}s", flush=True)
        results[split] = metrics(yte, clf.predict(Xte))
        results[split]['n_train'] = int(len(ytr)); results[split]['n_test'] = int(len(yte))
        print(f"[{split}] {results[split]}", flush=True)
        if split == 'random':
            random_clf = clf

    # OOD: random-trained model on OOD sample
    print("[ood] building on-the-fly features...", flush=True)
    ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")
    Xood = build_ood(ood, STATIC)
    y_ood = np.array([label_map.get(int(v), OTHER) for v in ood['coalescence_anchor'].values], dtype=np.int32)
    results['ood'] = metrics(y_ood, random_clf.predict(Xood))
    results['ood']['n_test'] = int(len(y_ood)); results['ood']['note'] = 'random-trained model'
    print(f"[ood] {results['ood']}", flush=True)

    out = {'baseline': 'LightGBM, 13 static + 27 order-invariant prefix-summary features, per-split train (ood=random model), 1.5M/200trees/depth8',
           'splits': results,
           'reference_family_row': {
               'static_xgboost': {'random':0.011,'bitlength':0.011,'residue':0.017,'ood':0.009},
               'lstm': {'random':0.767,'bitlength':0.760,'residue':0.626,'ood':0.304},
               'transformer': {'random':0.732,'bitlength':0.725,'residue':0.596,'ood':0.274}}}
    OUT.write_text(json.dumps(out, indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(out, indent=2)); print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
