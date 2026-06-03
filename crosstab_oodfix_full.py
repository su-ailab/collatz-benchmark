#!/usr/bin/env python3
"""
Full leak-free cross-tab (novel-orbit x anchor-visibility) on the bitlength-trained
checkpoint, scoring ALL THREE targets with the SAME train-only residual labels used by
retrain_ood_proper.py (so Table 2 is consistent with Table 1's BL-OOD column).
Also bootstrap 95% CI on the doubly-controlled (novel+hidden) family cell.

Writes results/transformer/crosstab_oodfix_full.json.
"""
import json, time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from tokenizer import tokenize_batch_from_df
from transformer_model import CollatzTransformer

CKPT = Path("checkpoints/transformer/ood_bitlength_best.pt")
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGETS = {'stopping_time_residual_decile':10,'max_altitude_log2_residual_decile':10,'family_guarded':101}
SHORT = {'stopping_time_residual_decile':'ST','max_altitude_log2_residual_decile':'MA','family_guarded':'Family'}


def train_only_labels(df, train_idx):
    bl = df['bit_length'].values.astype(np.float64)
    out = {}
    for tgt, col in [('stopping_time_residual_decile','stopping_time'),
                     ('max_altitude_log2_residual_decile','max_altitude_log2')]:
        y = df[col].values.astype(np.float64)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        reg = LinearRegression().fit(poly.fit_transform(bl[train_idx].reshape(-1,1)), y[train_idx])
        resid = y - reg.predict(poly.transform(bl.reshape(-1,1)))
        bounds = np.percentile(resid[train_idx], np.arange(10,100,10))
        out[tgt] = np.clip(np.digitize(resid, bounds), 0, 9).astype(np.int64)
    return out


def main():
    t0 = time.time()
    ck = torch.load(CKPT, map_location=DEV, weights_only=False); cfg = ck['config']; L = cfg['prefix_length']
    model = CollatzTransformer(input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
                              num_layers=cfg['num_layers'], num_classes=TARGETS, dropout=0.0, max_len=L+4).to(DEV)
    model.load_state_dict(ck['model_state_dict']); model.eval()

    df = pd.read_parquet("data/features_final.parquet",
                         columns=['odd_start','family_guarded','bit_length','stopping_time','max_altitude_log2'])
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top_k = set(fam_map['top_k_families']); OTHER = fam_map['other_id']
    lm = {old:i for i,old in enumerate(sorted(top_k))}
    fam = np.array([lm.get(int(v),OTHER) for v in df['family_guarded'].values], dtype=np.int64)
    anchor_arr = np.fromiter(set(json.load(open("data/anchor_vocabulary.json"))['anchors']), dtype=np.int64)

    sp = np.load("data/splits/bitlength.npz"); train_idx = sp['train']; test_idx = np.sort(sp['test'])
    lab = train_only_labels(df, train_idx)
    lab['family_guarded'] = fam
    train_odd = set(df['odd_start'].values[train_idx].tolist())
    odd = df['odd_start'].values

    chunk = 100_000
    P = {k: [] for k in TARGETS}; Y = {k: [] for k in TARGETS}; novel=[]; visible=[]
    for cid in np.unique(test_idx // chunk):
        m = (test_idx//chunk)==cid; gidx = test_idx[m]; lidx = gidx % chunk
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub = cdf.iloc[lidx]
        ocols = [f'orbit_prefix_{i}' for i in range(L)]
        orb = pd.to_numeric(pd.Series(sub[ocols].to_numpy().ravel()), errors='coerce').to_numpy().reshape(len(sub),L)
        vis = np.isin(np.where(np.isfinite(orb),orb,-1).astype(np.int64), anchor_arr).any(axis=1)
        tok, msk = tokenize_batch_from_df(sub, L)
        with torch.no_grad():
            pc={k:[] for k in TARGETS}
            for i in range(0,len(tok),4096):
                lg = model(torch.from_numpy(tok[i:i+4096]).to(DEV), torch.from_numpy(msk[i:i+4096]).to(DEV))
                for k in TARGETS: pc[k].append(lg[k].argmax(-1).cpu().numpy())
            for k in TARGETS: P[k].append(np.concatenate(pc[k]))
        for k in TARGETS: Y[k].append(lab[k][gidx])
        novel.append(np.array([odd[g] not in train_odd for g in gidx])); visible.append(vis)
        del cdf, sub, orb
    for k in TARGETS: P[k]=np.concatenate(P[k]); Y[k]=np.concatenate(Y[k])
    novel=np.concatenate(novel); visible=np.concatenate(visible)

    def cell(mask):
        n=int(mask.sum()); d={'n':n}
        for k in TARGETS:
            d[SHORT[k]] = None if n==0 else round(float(f1_score(Y[k][mask],P[k][mask],average='macro',zero_division=0)),4)
        return d
    cells = {'novel_hidden':novel&~visible,'novel_visible':novel&visible,'shared_hidden':~novel&~visible,
             'shared_visible':~novel&visible,'novel_all':novel,'all':np.ones(len(novel),bool)}
    out = {'checkpoint':str(CKPT),'n':int(len(novel)),'pct_novel':round(float(novel.mean()),4),
           'pct_anchor_visible':round(float(visible.mean()),4)}
    for nm,mk in cells.items(): out[nm]=cell(mk)

    # bootstrap CI on doubly-controlled family cell
    mk = novel & ~visible
    yf = Y['family_guarded'][mk]; pf = P['family_guarded'][mk]
    rng = np.random.RandomState(42); n=len(yf)
    # subsample for tractable bootstrap (n is ~2.9M)
    if n > 300000:
        sidx = rng.choice(n, 300000, replace=False); yf=yf[sidx]; pf=pf[sidx]; n=300000
    vals=[]
    for _ in range(300):
        b = rng.randint(0,n,n); vals.append(f1_score(yf[b],pf[b],average='macro',zero_division=0))
    lo,hi = np.percentile(vals,[2.5,97.5])
    out['novel_hidden_family_ci'] = {'point': round(float(f1_score(Y['family_guarded'][novel&~visible],
                                          P['family_guarded'][novel&~visible],average='macro',zero_division=0)),4),
                                     'ci95_lo':round(float(lo),4),'ci95_hi':round(float(hi),4),
                                     'n_boot':300,'boot_subsample':n}
    Path("results/transformer/crosstab_oodfix_full.json").write_text(json.dumps(out,indent=2))
    print("@@@RESULT@@@"); print(json.dumps(out,indent=2)); print(f"DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
