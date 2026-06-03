#!/usr/bin/env python3
"""
Recompute XGBoost residual-decile OOD cells with TRAIN-ONLY residual labels, per split,
so they are consistent with the deep-model retrain (retrain_ood_proper.py).

For split in {bitlength, residue}: refit poly2 E[target|bitlength] + decile boundaries on
that split's TRAIN only, train XGBoost on that split's train (13 features) against those
labels, evaluate on that split's test. Random column is unchanged (random train-only ≈
full-data fit). Writes results/xgb_residual_trainonly.json.
"""
import sys, json, time
import numpy as np, pandas as pd
import xgboost as xgb
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

FEATS = ['bit_length','log2_n','hamming_weight','trailing_zeros','longest_run_ones',
         'mod_4','mod_8','mod_16','mod_32','mod_3','mod_9','mod_27','v2_3n_plus_1']
SPLITS = ['bitlength','residue']

df = pd.read_parquet("data/features_final.parquet",
                     columns=FEATS+['stopping_time','max_altitude_log2'])
X = df[FEATS].values.astype(np.float32)
bl = df['bit_length'].values.astype(np.float64)

def trainonly_deciles(col, train_idx):
    y = df[col].values.astype(np.float64)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    reg = LinearRegression().fit(poly.fit_transform(bl[train_idx].reshape(-1,1)), y[train_idx])
    resid = y - reg.predict(poly.transform(bl.reshape(-1,1)))
    bounds = np.percentile(resid[train_idx], np.arange(10,100,10))
    return np.clip(np.digitize(resid, bounds), 0, 9).astype(np.int32)

out = {}
for split in SPLITS:
    sp = np.load(f"data/splits/{split}.npz"); tr, te = sp['train'], sp['test']
    out[split] = {}
    for tgt, col in [('stopping_time_residual_decile','stopping_time'),
                     ('max_altitude_log2_residual_decile','max_altitude_log2')]:
        t0=time.time()
        y = trainonly_deciles(col, tr)
        # low-level Booster API: fixed num_class=10, tolerates a decile class being absent in train
        params = dict(objective='multi:softmax', num_class=10, max_depth=6, eta=0.1,
                      subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                      tree_method='hist', device='cuda', seed=42, verbosity=0)
        dtr = xgb.DMatrix(X[tr], label=y[tr].astype(np.float32))
        dte = xgb.DMatrix(X[te])
        bst = xgb.train(params, dtr, num_boost_round=300)
        yp = bst.predict(dte).astype(int)
        f1 = round(float(f1_score(y[te], yp, average='macro', zero_division=0)),4)
        out[split][tgt] = f1
        print(f"{split} {tgt}: F1={f1} ({time.time()-t0:.0f}s)", flush=True)

Path("results/xgb_residual_trainonly.json").write_text(json.dumps(out, indent=2))
print("@@@RESULT@@@"); print(json.dumps(out, indent=2)); print("DONE", flush=True)
