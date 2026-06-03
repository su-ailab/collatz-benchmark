#!/usr/bin/env python3
"""
Test whether the family BL-OOD score depends on the LSTM readout/pooling choice.
Hypothesis: an underspecified bidirectional-pooling / readout detail could
explain BL-OOD variation across implementations.

Controlled ablation: identical data, identical 2-layer biLSTM(128/dir), identical
optimizer/epochs/batch -- ONLY the readout over the LSTM output varies:
  masked_mean : (mine) mean over non-padded positions of the concat fwd+bwd states
  last        : standard 'last hidden state' readout (h_n, both directions concat)
  unmasked_mean: mean over ALL positions incl padding (a common shortcut)
  max         : max-pool over non-padded positions

Train each on the bitlength-split train (<=20 bit), eval family Macro-F1 on the
21-23-bit test (BL-all) for seeds 1,2. Writes results/lstm_pooling_ablation.json.
"""
import sys, json, time, math
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import f1_score
from tokenizer import tokenize_batch_from_df

SEEDS = [int(x) for x in sys.argv[1:]] or [1, 2]
CFG = dict(prefix_length=20, batch_size=512, lr=3e-4, weight_decay=1e-4, epochs=30,
           warmup_steps=500, max_train=1_500_000, max_val=100_000, hidden_dim=128)
NCLASS = 101
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHUNK = 100_000
POOLINGS = ['masked_mean', 'last', 'unmasked_mean', 'max']
OUT = Path("results/lstm_pooling_ablation.json")


class BiLSTM(nn.Module):
    def __init__(self, pooling, input_dim=5, hidden=128, dropout=0.1):
        super().__init__()
        self.pooling = pooling
        self.input_proj = nn.Linear(input_dim, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.norm = nn.LayerNorm(hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden*2, hidden*2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden*2, NCLASS))

    def forward(self, tokens, mask):
        x = self.input_proj(tokens)
        lengths = mask.sum(1).long().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, (h_n, _) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)  # (B, L', 2H)
        L = out.size(1); m = mask[:, :L].unsqueeze(-1)
        if self.pooling == 'masked_mean':
            pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        elif self.pooling == 'unmasked_mean':
            pooled = out.mean(1)
        elif self.pooling == 'max':
            neg = out.masked_fill(m == 0, float('-inf'))
            pooled = neg.max(1).values
            pooled = torch.nan_to_num(pooled, neginf=0.0)
        elif self.pooling == 'last':
            # h_n: (num_layers*2, B, H) -> last layer fwd & bwd
            H = h_n.size(-1)
            h_fwd = h_n[-2]; h_bwd = h_n[-1]
            pooled = torch.cat([h_fwd, h_bwd], dim=-1)  # (B, 2H)
        pooled = self.drop(self.norm(pooled))
        return self.head(pooled)


def family_map(df):
    fm = json.load(open("results/xgboost/family_label_mapping.json"))
    top = set(fm['top_k_families']); OTHER = fm['other_id']
    lm = {o: i for i, o in enumerate(sorted(top))}
    return np.array([lm.get(int(v), OTHER) for v in df['family_guarded'].values], dtype=np.int64)


def subsample(df, idx, n, rng):
    if len(idx) <= n: return idx
    bl = df.iloc[idx]['bit_length'].values; sel = []
    per = n // len(np.unique(bl))
    for b in np.unique(bl):
        w = np.where(bl == b)[0]; sel.append(rng.choice(w, min(per, len(w)), replace=False))
    sel = np.concatenate(sel)
    if len(sel) < n:
        rem = np.setdiff1d(np.arange(len(idx)), sel)
        sel = np.concatenate([sel, rng.choice(rem, n-len(sel), replace=False)])
    return idx[rng.permutation(sel[:n])]


def tok(indices, fam, L):
    indices = np.sort(indices); T=[]; M=[]; Y=[]
    for cid in np.unique(indices // CHUNK):
        mk = (indices//CHUNK)==cid; g=indices[mk]; l=g%CHUNK
        cdf=pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub=cdf.iloc[l]
        t,m=tokenize_batch_from_df(sub,L); T.append(t); M.append(m); Y.append(fam[g]); del cdf,sub
    return np.concatenate(T),np.concatenate(M),np.concatenate(Y).astype(np.int64)


class DS(Dataset):
    def __init__(s,t,m,y): s.t=torch.from_numpy(t); s.m=torch.from_numpy(m); s.y=torch.from_numpy(y)
    def __len__(s): return len(s.t)
    def __getitem__(s,i): return s.t[i], s.m[i], s.y[i]


def run(pooling, seed, tr_ds, va_ds, test_idx, fam, L):
    torch.manual_seed(seed); np.random.seed(seed)
    model = BiLSTM(pooling).to(DEV)
    tl = DataLoader(tr_ds, batch_size=CFG['batch_size'], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    vl = DataLoader(va_ds, batch_size=1024, shuffle=False, num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    total=len(tl)*CFG['epochs']; warm=CFG['warmup_steps']
    sch=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s/warm if s<warm else 0.5*(1+math.cos(math.pi*(s-warm)/(total-warm))))
    best=-1; best_state=None
    for ep in range(CFG['epochs']):
        model.train()
        for t,m,y in tl:
            opt.zero_grad(); lg=model(t.to(DEV),m.to(DEV)); loss=F.cross_entropy(lg,y.to(DEV))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sch.step()
        model.eval(); P=[]; Yv=[]
        with torch.no_grad():
            for t,m,y in vl:
                P.append(model(t.to(DEV),m.to(DEV)).argmax(-1).cpu().numpy()); Yv.append(y.numpy())
        vf=f1_score(np.concatenate(Yv),np.concatenate(P),average='macro',zero_division=0)
        if vf>best: best=vf; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # eval BL-test
    model.eval(); ti=np.sort(test_idx); P=[]; Y=[]
    for cid in np.unique(ti//CHUNK):
        mk=(ti//CHUNK)==cid; g=ti[mk]; l=g%CHUNK
        cdf=pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub=cdf.iloc[l]
        t,m=tokenize_batch_from_df(sub,L); del cdf,sub
        with torch.no_grad():
            for i in range(0,len(t),4096):
                P.append(model(torch.from_numpy(t[i:i+4096]).to(DEV), torch.from_numpy(m[i:i+4096]).to(DEV)).argmax(-1).cpu().numpy())
        Y.append(fam[g])
    bl=round(float(f1_score(np.concatenate(Y),np.concatenate(P),average='macro',zero_division=0)),4)
    return round(float(best),4), bl


def main():
    t0=time.time(); print(f"seeds={SEEDS} poolings={POOLINGS}", flush=True)
    df=pd.read_parquet("data/features_final.parquet", columns=['bit_length','family_guarded'])
    fam=family_map(df); L=CFG['prefix_length']
    sp=np.load("data/splits/bitlength.npz"); tri,vi,tei=sp['train'],sp['val'],sp['test']
    out={'seeds':SEEDS,'note':'identical biLSTM, only readout varies; family BL-OOD','per':{}}
    for seed in SEEDS:
        rng=np.random.RandomState(seed)
        trs=subsample(df,tri,CFG['max_train'],rng)
        vas=vi if len(vi)<=CFG['max_val'] else vi[rng.choice(len(vi),CFG['max_val'],replace=False)]
        print(f"[seed {seed}] tokenizing...", flush=True)
        tt,tm,ty=tok(trs,fam,L); vt,vm,vy=tok(vas,fam,L)
        tr_ds=DS(tt,tm,ty); va_ds=DS(vt,vm,vy)
        out['per'][str(seed)]={}
        for pl in POOLINGS:
            v,bl=run(pl,seed,tr_ds,va_ds,tei,fam,L)
            out['per'][str(seed)][pl]={'val_f1':v,'bl_ood_f1':bl}
            print(f"[seed {seed}] pooling={pl:13s} val={v:.4f} BL-OOD={bl:.4f}", flush=True)
            torch.cuda.empty_cache()
        OUT.write_text(json.dumps(out,indent=2))
    out['reference']={'masked_mean_BL':0.711}
    OUT.write_text(json.dumps(out,indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(out,indent=2)); print(f"DONE {time.time()-t0:.0f}s", flush=True)


if __name__=='__main__':
    main()
