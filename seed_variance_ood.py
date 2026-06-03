#!/usr/bin/env python3
"""
Multi-seed investigation of the OOD family cells (cross-scale family prediction).

For each seed, train transformer AND LSTM on the bit-length-split train (<=20 bit),
evaluate family Macro-F1 on the 21-23-bit test set for:
  - all (C4 / C5)
  - novel-orbit AND anchor-hidden (C13, the headline doubly-controlled cell)

Goal: characterize cross-seed variance of the headline doubly-controlled number
and test whether 'LSTM matches transformer' survives across seeds
(seed 42: LSTM 0.667 >= TF 0.632).

Seeds 1,2,3 here; seed 42 already in results/ood_retrain_bitlength.json +
results/transformer/crosstab_oodfix_full.json. Writes results/seed_variance_ood.json.
"""
import sys, json, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import f1_score

from tokenizer import tokenize_batch_from_df
from transformer_model import CollatzTransformer
from train_lstm import CollatzLSTM

SEEDS = [int(s) for s in sys.argv[1:]] or [1, 2, 3]
CFG = dict(prefix_length=20, batch_size=512, lr=3e-4, weight_decay=1e-4, epochs=30,
           warmup_steps=500, max_train=1_500_000, max_val=100_000,
           d_model=128, nhead=4, num_layers=4, dropout=0.1, hidden_dim=128)
TARGETS = {'family_guarded': 101}   # family only; residual cells already covered
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHUNK = 100_000
OUT = Path("results/seed_variance_ood.json")


def family_map(df):
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top_k = set(fam_map['top_k_families']); OTHER = fam_map['other_id']
    lm = {old: i for i, old in enumerate(sorted(top_k))}
    return np.array([lm.get(int(v), OTHER) for v in df['family_guarded'].values], dtype=np.int64)


class DS(Dataset):
    def __init__(self, t, m, y):
        self.t = torch.from_numpy(t); self.m = torch.from_numpy(m); self.y = torch.from_numpy(y)
    def __len__(self): return len(self.t)
    def __getitem__(self, i): return {'tokens': self.t[i], 'mask': self.m[i], 'family_guarded': self.y[i]}


def stratified_subsample(df, train_idx, max_train, rng):
    if len(train_idx) <= max_train:
        return train_idx
    bl = df.iloc[train_idx]['bit_length'].values
    sel = []
    for b in np.unique(bl):
        idx = np.where(bl == b)[0]
        per = max_train // len(np.unique(bl))
        sel.append(rng.choice(idx, min(per, len(idx)), replace=False))
    sel = np.concatenate(sel)
    if len(sel) < max_train:
        rem = np.setdiff1d(np.arange(len(train_idx)), sel)
        sel = np.concatenate([sel, rng.choice(rem, max_train - len(sel), replace=False)])
    return train_idx[rng.permutation(sel[:max_train])]


def tok_idx(indices, fam, L):
    indices = np.sort(indices)
    toks, masks, ys = [], [], []
    for cid in np.unique(indices // CHUNK):
        m = (indices // CHUNK) == cid
        gidx = indices[m]; lidx = gidx % CHUNK
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub = cdf.iloc[lidx]
        t, k = tokenize_batch_from_df(sub, L)
        toks.append(t); masks.append(k); ys.append(fam[gidx]); del cdf, sub
    return np.concatenate(toks), np.concatenate(masks), np.concatenate(ys).astype(np.int64)


def make_model(kind):
    if kind == 'transformer':
        return CollatzTransformer(input_dim=5, d_model=CFG['d_model'], nhead=CFG['nhead'],
                                  num_layers=CFG['num_layers'], num_classes=TARGETS,
                                  dropout=CFG['dropout'], max_len=CFG['prefix_length'] + 4).to(DEV)
    return CollatzLSTM(input_dim=5, hidden_dim=CFG['hidden_dim'], num_layers=2,
                       num_classes=TARGETS, dropout=CFG['dropout'], bidirectional=True).to(DEV)


def train(kind, tr_ds, va_ds, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(kind)
    tl = DataLoader(tr_ds, batch_size=CFG['batch_size'], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    vl = DataLoader(va_ds, batch_size=CFG['batch_size']*2, shuffle=False, num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    total = len(tl)*CFG['epochs']; warm = CFG['warmup_steps']
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s/warm if s < warm else 0.5*(1+math.cos(math.pi*(s-warm)/(total-warm))))
    best = -1; best_state = None
    for ep in range(CFG['epochs']):
        model.train()
        for b in tl:
            opt.zero_grad()
            out = model(b['tokens'].to(DEV), b['mask'].to(DEV))
            loss = F.cross_entropy(out['family_guarded'], b['family_guarded'].to(DEV))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        model.eval(); P=[]; Y=[]
        with torch.no_grad():
            for b in vl:
                P.append(model(b['tokens'].to(DEV), b['mask'].to(DEV))['family_guarded'].argmax(-1).cpu().numpy())
                Y.append(b['family_guarded'].numpy())
        f1 = f1_score(np.concatenate(Y), np.concatenate(P), average='macro', zero_division=0)
        if f1 > best: best = f1; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, round(float(best), 4)


def eval_bl(model, test_idx, fam, anchor_arr, train_odd, L):
    model.eval()
    test_idx = np.sort(test_idx)
    P=[]; Yf=[]; novel=[]; vis=[]
    for cid in np.unique(test_idx // CHUNK):
        m = (test_idx // CHUNK) == cid
        gidx = test_idx[m]; lidx = gidx % CHUNK
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub = cdf.iloc[lidx]
        ocols = [f'orbit_prefix_{i}' for i in range(L)]
        orb = pd.to_numeric(pd.Series(sub[ocols].to_numpy().ravel()), errors='coerce').to_numpy().reshape(len(sub), L)
        v = np.isin(np.where(np.isfinite(orb), orb, -1).astype(np.int64), anchor_arr).any(axis=1)
        t, k = tokenize_batch_from_df(sub, L)
        with torch.no_grad():
            pp=[]
            for i in range(0, len(t), 4096):
                pp.append(model(torch.from_numpy(t[i:i+4096]).to(DEV), torch.from_numpy(k[i:i+4096]).to(DEV))['family_guarded'].argmax(-1).cpu().numpy())
        P.append(np.concatenate(pp)); Yf.append(fam[gidx])
        vis.append(v); del cdf, sub, orb
    P=np.concatenate(P); Yf=np.concatenate(Yf); vis=np.concatenate(vis)
    return P, Yf, vis


def main():
    t0 = time.time()
    print(f"seeds={SEEDS} device={DEV}", flush=True)
    df = pd.read_parquet("data/features_final.parquet", columns=['bit_length','odd_start','family_guarded'])
    fam = family_map(df)
    anchor_arr = np.fromiter(set(json.load(open("data/anchor_vocabulary.json"))['anchors']), dtype=np.int64)
    sp = np.load("data/splits/bitlength.npz")
    train_idx, val_idx, test_idx = sp['train'], sp['val'], sp['test']
    train_odd = set(df['odd_start'].values[train_idx].tolist())
    odd_test = df['odd_start'].values  # for novelty on test

    L = CFG['prefix_length']
    results = {'seeds': SEEDS, 'note': 'family BL-OOD across seeds; seed42 is in ood_retrain_bitlength.json/crosstab_oodfix_full.json'}
    per_seed = {}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        tr_sub = stratified_subsample(df, train_idx, CFG['max_train'], rng)
        va_sub = val_idx if len(val_idx) <= CFG['max_val'] else val_idx[rng.choice(len(val_idx), CFG['max_val'], replace=False)]
        ttok, tmask, ty = tok_idx(tr_sub, fam, L)
        vtok, vmask, vy = tok_idx(va_sub, fam, L)
        tr_ds = DS(ttok, tmask, ty); va_ds = DS(vtok, vmask, vy)
        seed_res = {}
        for kind in ['transformer', 'lstm']:
            model, valf1 = train(kind, tr_ds, va_ds, seed)
            P, Yf, vis = eval_bl(model, test_idx, fam, anchor_arr, train_odd, L)
            # novelty per test element (recompute aligned to sorted test_idx)
            ts = np.sort(test_idx)
            novel = np.array([odd_test[g] not in train_odd for g in ts])
            allf1 = round(float(f1_score(Yf, P, average='macro', zero_division=0)), 4)
            cell = novel & ~vis
            nhf1 = round(float(f1_score(Yf[cell], P[cell], average='macro', zero_division=0)), 4)
            seed_res[kind] = {'val_family_f1': valf1, 'bl_all': allf1, 'novel_hidden': nhf1, 'n_novel_hidden': int(cell.sum())}
            print(f"seed {seed} {kind}: val={valf1} bl_all={allf1} novel_hidden={nhf1}", flush=True)
            del model; torch.cuda.empty_cache()
        per_seed[str(seed)] = seed_res
        OUT.write_text(json.dumps({**results, 'per_seed': per_seed}, indent=2))  # checkpoint each seed
    # add seed42 reference for convenience
    per_seed['42_reference'] = {
        'transformer': {'bl_all': 0.632, 'novel_hidden': 0.385},
        'lstm': {'bl_all': 0.667, 'novel_hidden': None},
        'source': 'ood_retrain_bitlength.json + crosstab_oodfix_full.json'}
    out = {**results, 'per_seed': per_seed}
    OUT.write_text(json.dumps(out, indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(out, indent=2)); print(f"DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
