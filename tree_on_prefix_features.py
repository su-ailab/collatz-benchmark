#!/usr/bin/env python3
"""
A strong, defensible tabular baseline for the
101-class family task, to test whether the 0.01-vs-0.73 headline is unfair.

Design goals (to pre-empt "you didn't try hard enough on the tree"):
- Give the tree ORDER-INVARIANT summary statistics of the same per-step quantities
  the transformer sees and mean-pools over (log2 orbit value, mod-8, v2 exponent,
  bit-length, hamming-density), computed across the L=20 visible prefix:
  mean / std / min / max / first / last for each -> ~30 features.
- PLUS the min and argmin of log2(orbit value): the smallest value reached and when,
  which is directly informative about the coalescence anchor (a fair shot at the task).
- PLUS the 13 static arithmetic features of n.
- Train at 1.5M (matching the transformer), 200 trees, on the RANDOM split.

Same family label mapping (top-100 + Other). Reports macro-F1, balanced accuracy,
named-vs-Other breakdown. Saves results/xgboost/tree_on_prefix_features.json.
"""
import json, time
import numpy as np
import pandas as pd
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import f1_score, balanced_accuracy_score

OUT = Path("results/xgboost/tree_on_prefix_features.json")
L = 20
TRAIN_SUB = 1_500_000
TEST_SUB = 500_000
RNG = np.random.RandomState(42)

STATIC = ['bit_length','log2_n','hamming_weight','trailing_zeros','longest_run_ones',
          'mod_4','mod_8','mod_16','mod_32','mod_3','mod_9','mod_27','v2_3n_plus_1']
ORBIT = [f'orbit_prefix_{i}' for i in range(L)]
V2 = [f'v2_prefix_{i}' for i in range(L)]


def summarize(sub):
    """Order-invariant prefix summary features (N, D) from an orbits chunk slice."""
    n = len(sub)
    # orbit values -> log2 (values can be huge bigints; coerce safely, 0/pad -> nan)
    ov = sub[ORBIT].to_numpy()
    ovf = pd.to_numeric(pd.Series(ov.ravel()), errors='coerce').to_numpy().reshape(ov.shape)
    valid = np.isfinite(ovf) & (ovf > 0)
    logv = np.where(valid, np.log2(np.where(valid, ovf, 1.0)), np.nan)   # (N,L)
    # mod 8 of orbit value (same as a tokenizer feature)
    mod8 = np.where(valid, ovf % 8, np.nan)
    # v2 exponents
    v2 = sub[V2].to_numpy().astype(np.float64)
    # bit-length of orbit value
    bl = np.where(valid, np.floor(logv) + 1, np.nan)

    def stats(a):
        return np.stack([np.nanmean(a,1), np.nanstd(a,1), np.nanmin(a,1),
                         np.nanmax(a,1), a[:,0], np.nan_to_num(a[np.arange(n), (np.isfinite(a).sum(1)-1).clip(0)])], 1)

    feats = [stats(logv), stats(mod8), stats(v2), stats(bl)]   # 4 x (N,6) = 24
    # explicit anchor-proximity: min log2, argmin position, n valid steps
    argmin = np.nanargmin(np.where(np.isfinite(logv), logv, np.inf), axis=1).astype(np.float64)
    nvalid = valid.sum(1).astype(np.float64)
    extra = np.stack([np.nanmin(logv,1), argmin, nvalid], 1)    # (N,3)
    X = np.concatenate(feats + [extra], axis=1)                 # (N, 27)
    return np.nan_to_num(X, nan=0.0).astype(np.float32)


def build(indices, df_static):
    chunk = 100_000
    parts, order = [], []
    for cid in np.unique(indices // chunk):
        m = (indices // chunk) == cid
        gidx = indices[m]; lidx = gidx % chunk
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet",
                              columns=ORBIT + V2)
        sub = cdf.iloc[lidx]
        Xs = summarize(sub)
        Xstat = df_static.iloc[gidx][STATIC].to_numpy().astype(np.float32)
        parts.append(np.concatenate([Xstat, Xs], axis=1))
        order.append(gidx)
        del cdf, sub
    return np.concatenate(parts), np.concatenate(order)


def main():
    t0 = time.time()
    df = pd.read_parquet("data/features_final.parquet", columns=STATIC + ['family_guarded'])
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top = sorted(int(x) for x in fam_map['top_k_families']); OTHER = int(fam_map['other_id'])
    label_map = {old: i for i, old in enumerate(top)}
    y_all = np.array([label_map.get(int(v), OTHER) for v in df['family_guarded'].values], dtype=np.int32)
    num_class = len(top) + 1

    sp = np.load("data/splits/random.npz")
    tr, te = sp['train'], sp['test']
    if len(tr) > TRAIN_SUB: tr = tr[RNG.choice(len(tr), TRAIN_SUB, replace=False)]
    if len(te) > TEST_SUB: te = te[RNG.choice(len(te), TEST_SUB, replace=False)]
    print(f"train {len(tr):,} | test {len(te):,} | classes {num_class}", flush=True)

    print("building train features...", flush=True); Xtr, otr = build(tr, df); ytr = y_all[otr]
    print("building test features...", flush=True);  Xte, ote = build(te, df); yte = y_all[ote]
    print(f"feature dim = {Xtr.shape[1]} (13 static + 27 prefix-summary)", flush=True)

    params = dict(objective='multiclass', num_class=num_class, max_depth=8,
                  learning_rate=0.1, n_estimators=200, subsample=0.8,
                  colsample_bytree=0.8, min_child_samples=50, random_state=42,
                  verbose=-1, num_threads=8)
    print("training LightGBM...", flush=True); t1 = time.time()
    clf = lgb.LGBMClassifier(**params); clf.fit(Xtr, ytr)
    print(f"  trained in {time.time()-t1:.0f}s", flush=True)

    yp = clf.predict(Xte)
    macro = float(f1_score(yte, yp, average='macro', zero_division=0))
    bal = float(balanced_accuracy_score(yte, yp))
    per = f1_score(yte, yp, average=None, labels=list(range(num_class)), zero_division=0)
    res = {
        'task': 'family_guarded 101-class, RANDOM split',
        'baseline': 'LightGBM on 13 static + 27 order-invariant prefix-summary features (1.5M train, 200 trees, depth 8)',
        'n_train': int(len(ytr)), 'n_test': int(len(yte)), 'feature_dim': int(Xtr.shape[1]),
        'macro_f1': round(macro, 4),
        'balanced_accuracy': round(bal, 4),
        'macro_f1_excl_other': round(float(f1_score(yte[yte!=OTHER], yp[yte!=OTHER], average='macro', zero_division=0)), 4),
        'other_class_f1': round(float(per[OTHER]), 4),
        'named_families_mean_f1': round(float(np.mean(per[[i for i in range(num_class) if i!=OTHER]])), 4),
        'reference': {'static_xgboost_random': 0.0113, 'transformer_random': 0.7318, 'lstm_random': 0.767},
    }
    OUT.write_text(json.dumps(res, indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(res, indent=2)); print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
