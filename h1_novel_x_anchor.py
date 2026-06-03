#!/usr/bin/env python3
"""
H1 review experiment: cross novel-orbit x anchor-visibility on the bit-length holdout.

Round-1 review found the paper reports novel-orbit family F1=0.70 as "genuine
generalization" while separately admitting the model leans on the anchor being
visible in the prefix. Those are DIFFERENT partitions and were never crossed.
This crosses them on the full BL-holdout TEST set and scores all three targets:

  novel-orbit  = test number's odd part was NOT present in the BL-holdout train set
  anchor-vis   = the coalescence anchor appears within the first L=20 orbit steps

The doubly-clean cell (novel orbit AND anchor hidden) is the cleanest possible
generalization test: unseen orbit AND no visible-anchor shortcut.

Saves results/transformer/novel_x_anchor.json.
"""
import json, time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import f1_score

from tokenizer import tokenize_batch_from_df
from transformer_model import CollatzTransformer

RESULTS_DIR = Path("results/transformer")
CKPT = Path("checkpoints/transformer/best_model.pt")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGETS = {'stopping_time_residual_decile': 10,
           'max_altitude_log2_residual_decile': 10,
           'family_guarded': 101}
SHORT = {'stopping_time_residual_decile': 'ST',
         'max_altitude_log2_residual_decile': 'MA',
         'family_guarded': 'Family'}
SUBSAMPLE = None  # None = full BL-holdout test (directly comparable to paper table)
RNG = np.random.RandomState(42)


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    cfg = ckpt['config']; L = cfg['prefix_length']
    model = CollatzTransformer(input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
                               num_layers=cfg['num_layers'], num_classes=TARGETS,
                               dropout=0.0, max_len=L+4).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    print(f"Loaded L={L} model", flush=True)

    anchor_set = set(json.load(open("data/anchor_vocabulary.json"))['anchors'])
    anchor_arr = np.fromiter(anchor_set, dtype=np.int64)

    feats = pd.read_parquet("data/features_final.parquet",
                            columns=['odd_start', 'family_guarded',
                                     'stopping_time_residual_decile',
                                     'max_altitude_log2_residual_decile'])
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top_k = set(fam_map['top_k_families']); OTHER = fam_map['other_id']
    label_map = {old: i for i, old in enumerate(sorted(top_k))}
    family_mapped = np.array([label_map.get(int(v), OTHER)
                              for v in feats['family_guarded'].values], dtype=np.int64)
    st_lab = feats['stopping_time_residual_decile'].values.astype(np.int64)
    ma_lab = feats['max_altitude_log2_residual_decile'].values.astype(np.int64)
    odd_start = feats['odd_start'].values

    sp = np.load("data/splits/bitlength.npz")
    train_idx, test_idx = sp['train'], sp['test']
    train_odd = set(odd_start[train_idx].tolist())
    print(f"train odd-parts: {len(train_odd):,}", flush=True)

    if SUBSAMPLE and len(test_idx) > SUBSAMPLE:
        test_idx = test_idx[RNG.choice(len(test_idx), SUBSAMPLE, replace=False)]
    print(f"test set: {len(test_idx):,}", flush=True)

    chunk = 100_000
    P = {k: [] for k in TARGETS}
    Lb = {'family_guarded': [], 'stopping_time_residual_decile': [], 'max_altitude_log2_residual_decile': []}
    novel = []; visible = []
    chunk_ids = np.unique(test_idx // chunk)
    for ci, cid in enumerate(chunk_ids):
        m = (test_idx // chunk) == cid
        gidx = test_idx[m]; lidx = gidx % chunk
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
        sub = cdf.iloc[lidx]
        ocols = [f'orbit_prefix_{i}' for i in range(L)]
        orb_raw = sub[ocols].to_numpy()
        orb = pd.to_numeric(pd.Series(orb_raw.ravel()), errors='coerce').to_numpy().reshape(orb_raw.shape)
        vis = np.isin(np.where(np.isfinite(orb), orb, -1).astype(np.int64), anchor_arr).any(axis=1)
        tok, msk = tokenize_batch_from_df(sub, L)
        with torch.no_grad():
            pc = {k: [] for k in TARGETS}
            for i in range(0, len(tok), 1024):
                t = torch.from_numpy(tok[i:i+1024]).to(DEVICE)
                mm = torch.from_numpy(msk[i:i+1024]).to(DEVICE)
                lg = model(t, mm)
                for k in TARGETS:
                    pc[k].append(lg[k].argmax(-1).cpu().numpy())
            for k in TARGETS:
                P[k].append(np.concatenate(pc[k]))
        Lb['family_guarded'].append(family_mapped[gidx])
        Lb['stopping_time_residual_decile'].append(st_lab[gidx])
        Lb['max_altitude_log2_residual_decile'].append(ma_lab[gidx])
        visible.append(vis)
        novel.append(np.array([odd_start[g] not in train_odd for g in gidx]))
        del cdf, sub
        if (ci+1) % 10 == 0:
            print(f"  {ci+1}/{len(chunk_ids)} chunks", flush=True)

    for k in TARGETS:
        P[k] = np.concatenate(P[k]); Lb[k] = np.concatenate(Lb[k])
    visible = np.concatenate(visible); novel = np.concatenate(novel)
    print(f"\nAnchor visible: {visible.mean():.1%}  novel: {novel.mean():.1%}", flush=True)

    def cell_scores(mask):
        n = int(mask.sum())
        d = {'n': n}
        for k in TARGETS:
            d[SHORT[k]] = (None if n == 0 else
                           round(float(f1_score(Lb[k][mask], P[k][mask], average='macro', zero_division=0)), 4))
        return d

    out = {'split': 'bitlength_holdout_test', 'n': int(len(novel)),
           'pct_novel': round(float(novel.mean()), 4),
           'pct_anchor_visible': round(float(visible.mean()), 4)}
    cells = {
        'novel_hidden':  novel & ~visible,
        'novel_visible': novel & visible,
        'shared_hidden': ~novel & ~visible,
        'shared_visible': ~novel & visible,
        'novel_all':     novel,
        'hidden_all':    ~visible,
        'all':           np.ones(len(novel), dtype=bool),
    }
    for name, mask in cells.items():
        out[name] = cell_scores(mask)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR/"novel_x_anchor.json").write_text(json.dumps(out, indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(out, indent=2))
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
