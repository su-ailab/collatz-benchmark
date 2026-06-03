#!/usr/bin/env python3
"""
Proper OOD retrain: train deep models on a SPLIT's OWN train set, eval on its test set.

Fixes the leak where transformer/LSTM trained on the random split (all bit-lengths)
were evaluated on the bitlength/residue holdout test sets and reported as OOD.

For the given split we also RE-FIT the residual targets (poly2 regression + decile
boundaries) on that split's TRAIN ONLY (fixing the separate train-only-residualization
issue), and use those leak-free labels for both training and evaluation.

Usage: python3 retrain_ood_proper.py <split>   where split in {bitlength, residue}
Outputs:
  checkpoints/transformer/ood_<split>_best.pt
  checkpoints/lstm/ood_<split>_best.pt
  results/ood_retrain_<split>.json   (transformer + lstm test metrics on this split)
"""
import sys, json, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

from tokenizer import tokenize_batch_from_df, CONFIG as TOK_CONFIG
from transformer_model import CollatzTransformer
from train_lstm import CollatzLSTM

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'bitlength'
assert SPLIT in ('bitlength', 'residue')

CFG = dict(prefix_length=20, batch_size=512, lr=3e-4, weight_decay=1e-4, epochs=30,
           warmup_steps=500, max_train=1_500_000, max_val=100_000, seed=42,
           d_model=128, nhead=4, num_layers=4, dropout=0.1, hidden_dim=128)
TARGETS = {'stopping_time_residual_decile': 10, 'max_altitude_log2_residual_decile': 10, 'family_guarded': 101}
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHUNK = 100_000


def refit_residual_deciles_trainonly(df, train_idx):
    """Refit poly2 E[target|bitlength] + decile boundaries on TRAIN only; relabel all rows."""
    bl = df['bit_length'].values.astype(np.float64)
    out = {}
    for tgt in ['stopping_time', 'max_altitude_log2']:
        y = df[tgt].values.astype(np.float64)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        Xtr = poly.fit_transform(bl[train_idx].reshape(-1, 1))
        reg = LinearRegression().fit(Xtr, y[train_idx])
        Xall = poly.transform(bl.reshape(-1, 1))
        resid = y - reg.predict(Xall)
        bounds = np.percentile(resid[train_idx], np.arange(10, 100, 10))  # train-only boundaries
        out[f'{tgt}_residual_decile'] = np.clip(np.digitize(resid, bounds), 0, 9).astype(np.int64)
    return out


def family_map(df):
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top_k = set(fam_map['top_k_families']); OTHER = fam_map['other_id']
    lm = {old: i for i, old in enumerate(sorted(top_k))}
    return np.array([lm.get(int(v), OTHER) for v in df['family_guarded'].values], dtype=np.int64)


def tok_indices(indices, labels_by_name, prefix_length):
    indices = np.sort(indices)
    chunk_ids = np.unique(indices // CHUNK)
    toks, masks, order = [], [], []
    for cid in chunk_ids:
        m = (indices // CHUNK) == cid
        gidx = indices[m]; lidx = gidx % CHUNK
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
        sub = cdf.iloc[lidx]
        t, k = tokenize_batch_from_df(sub, prefix_length)
        toks.append(t); masks.append(k); order.append(gidx)
        del cdf, sub
    toks = np.concatenate(toks); masks = np.concatenate(masks); order = np.concatenate(order)
    lab = {k: v[order].astype(np.int64) for k, v in labels_by_name.items()}
    return toks, masks, lab


class DS(Dataset):
    def __init__(self, t, m, lab):
        self.t = torch.from_numpy(t); self.m = torch.from_numpy(m)
        self.lab = {k: torch.from_numpy(v) for k, v in lab.items()}
    def __len__(self): return len(self.t)
    def __getitem__(self, i):
        d = {'tokens': self.t[i], 'mask': self.m[i]}
        for k, v in self.lab.items(): d[k] = v[i]
        return d


def stratified_subsample(df, train_idx, max_train, rng):
    if len(train_idx) <= max_train:
        return train_idx
    bl = df.iloc[train_idx]['bit_length'].values
    sel = []
    ubl = np.unique(bl); per = max_train // len(ubl)
    for b in ubl:
        idx = np.where(bl == b)[0]
        sel.append(rng.choice(idx, min(per, len(idx)), replace=False))
    sel = np.concatenate(sel)
    if len(sel) < max_train:
        rem = np.setdiff1d(np.arange(len(train_idx)), sel)
        sel = np.concatenate([sel, rng.choice(rem, max_train - len(sel), replace=False)])
    sel = rng.permutation(sel[:max_train])
    return train_idx[sel]


def make_model(kind):
    if kind == 'transformer':
        return CollatzTransformer(input_dim=5, d_model=CFG['d_model'], nhead=CFG['nhead'],
                                  num_layers=CFG['num_layers'], num_classes=TARGETS,
                                  dropout=CFG['dropout'], max_len=CFG['prefix_length'] + 4).to(DEV)
    return CollatzLSTM(input_dim=5, hidden_dim=CFG['hidden_dim'], num_layers=2,
                       num_classes=TARGETS, dropout=CFG['dropout'], bidirectional=True).to(DEV)


def train_model(kind, train_ds, val_ds):
    model = make_model(kind)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{kind}] params={n_params:,}", flush=True)
    tl = DataLoader(train_ds, batch_size=CFG['batch_size'], shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True)
    vl = DataLoader(val_ds, batch_size=CFG['batch_size']*2, shuffle=False, num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    total = len(tl) * CFG['epochs']; warm = CFG['warmup_steps']
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s/warm if s < warm else 0.5*(1+math.cos(math.pi*(s-warm)/(total-warm))))
    tw = {'stopping_time_residual_decile':1.0,'max_altitude_log2_residual_decile':1.0,'family_guarded':2.0}
    best = -1; best_state = None
    for ep in range(CFG['epochs']):
        model.train(); t0 = time.time()
        for b in tl:
            tk = b['tokens'].to(DEV); mk = b['mask'].to(DEV)
            opt.zero_grad(); out = model(tk, mk); loss = 0
            for nm, lg in out.items():
                loss = loss + tw[nm]*F.cross_entropy(lg, b[nm].to(DEV))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        # val
        model.eval(); preds={k:[] for k in TARGETS}; labs={k:[] for k in TARGETS}
        with torch.no_grad():
            for b in vl:
                out = model(b['tokens'].to(DEV), b['mask'].to(DEV))
                for k in TARGETS:
                    preds[k].append(out[k].argmax(-1).cpu().numpy()); labs[k].append(b[k].numpy())
        f1s = {k: f1_score(np.concatenate(labs[k]), np.concatenate(preds[k]), average='macro', zero_division=0) for k in TARGETS}
        avg = float(np.mean(list(f1s.values())))
        print(f"[{kind}] ep{ep+1}/{CFG['epochs']} fam={f1s['family_guarded']:.4f} "
              f"ST={f1s['stopping_time_residual_decile']:.4f} MA={f1s['max_altitude_log2_residual_decile']:.4f} "
              f"avg={avg:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if avg > best:
            best = avg; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def eval_on_test(model, test_idx, labels_by_name, prefix_length):
    model.eval()
    test_idx = np.sort(test_idx)
    chunk_ids = np.unique(test_idx // CHUNK)
    preds = {k: [] for k in TARGETS}; labs = {k: [] for k in TARGETS}
    for cid in chunk_ids:
        m = (test_idx // CHUNK) == cid
        gidx = test_idx[m]; lidx = gidx % CHUNK
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub = cdf.iloc[lidx]
        t, k = tokenize_batch_from_df(sub, prefix_length); del cdf, sub
        with torch.no_grad():
            for i in range(0, len(t), 1024):
                out = model(torch.from_numpy(t[i:i+1024]).to(DEV), torch.from_numpy(k[i:i+1024]).to(DEV))
                for nm in TARGETS: preds[nm].append(out[nm].argmax(-1).cpu().numpy())
        for nm in TARGETS: labs[nm].append(labels_by_name[nm][gidx])
        del t, k
    res = {}
    for nm in TARGETS:
        p = np.concatenate(preds[nm]); y = np.concatenate(labs[nm])
        res[nm] = {'macro_f1': round(float(f1_score(y, p, average='macro', zero_division=0)), 4),
                   'balanced_accuracy': round(float(balanced_accuracy_score(y, p)), 4)}
    res['n_test'] = int(len(test_idx))
    return res


def main():
    t0 = time.time()
    print(f"=== Proper OOD retrain on split={SPLIT} (device {DEV}) ===", flush=True)
    torch.manual_seed(CFG['seed']); np.random.seed(CFG['seed'])
    rng = np.random.RandomState(CFG['seed'])

    df = pd.read_parquet("data/features_final.parquet",
                         columns=['bit_length','stopping_time','max_altitude_log2','family_guarded'])
    sp = np.load(f"data/splits/{SPLIT}.npz")
    train_idx, val_idx, test_idx = sp['train'], sp['val'], sp['test']
    print(f"split sizes: train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,}", flush=True)

    # leak-free labels: residuals refit on THIS split's train; family is intrinsic
    labels = refit_residual_deciles_trainonly(df, train_idx)
    labels['family_guarded'] = family_map(df)

    # train/val index selection (mirror original stratified subsample)
    tr_sub = stratified_subsample(df, train_idx, CFG['max_train'], rng)
    va_sub = val_idx if len(val_idx) <= CFG['max_val'] else val_idx[rng.choice(len(val_idx), CFG['max_val'], replace=False)]
    print(f"using train={len(tr_sub):,} val={len(va_sub):,}", flush=True)

    print("tokenizing train/val...", flush=True)
    ttok, tmask, tlab = tok_indices(tr_sub, labels, CFG['prefix_length'])
    vtok, vmask, vlab = tok_indices(va_sub, labels, CFG['prefix_length'])
    train_ds = DS(ttok, tmask, tlab); val_ds = DS(vtok, vmask, vlab)

    out = {'split': SPLIT, 'residual_relabel': 'train-only poly2 + train-only decile bounds',
           'train_size': int(len(tr_sub))}
    for kind, ckpt_dir in [('transformer', 'checkpoints/transformer'), ('lstm', 'checkpoints/lstm')]:
        print(f"\n----- training {kind} on {SPLIT}-train -----", flush=True)
        model = train_model(kind, train_ds, val_ds)
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        torch.save({'model_state_dict': model.state_dict(), 'config': CFG, 'split': SPLIT},
                   f"{ckpt_dir}/ood_{SPLIT}_best.pt")
        print(f"[{kind}] evaluating on {SPLIT}-test ({len(test_idx):,})...", flush=True)
        out[kind] = eval_on_test(model, test_idx, labels, CFG['prefix_length'])
        print(f"[{kind}] {SPLIT}-test: " + ", ".join(f"{k.split('_')[0]}={out[kind][k]['macro_f1']}" for k in TARGETS), flush=True)
        del model; torch.cuda.empty_cache()

    Path("results").mkdir(exist_ok=True)
    Path(f"results/ood_retrain_{SPLIT}.json").write_text(json.dumps(out, indent=2))
    print(f"\n@@@RESULT@@@\n{json.dumps(out, indent=2)}\nTotal {time.time()-t0:.0f}s\nDONE", flush=True)


if __name__ == '__main__':
    main()
