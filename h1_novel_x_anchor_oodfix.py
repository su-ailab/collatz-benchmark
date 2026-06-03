#!/usr/bin/env python3
"""
Recompute the doubly-controlled (novel-orbit x anchor-visibility) family cells on the
LEAK-FREE checkpoint: the transformer trained ONLY on the bitlength-split train (<=20 bit),
evaluated on the 21-23-bit test set. Now 'novel orbit = odd part not in bitlength-train'
matches the actual training set, so the doubly-controlled cell is genuinely clean.

Mirrors h1_novel_x_anchor.py but with CKPT = checkpoints/transformer/ood_bitlength_best.pt.
Writes results/transformer/novel_x_anchor_oodfix.json.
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
CKPT = Path("checkpoints/transformer/ood_bitlength_best.pt")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGETS = {'stopping_time_residual_decile': 10, 'max_altitude_log2_residual_decile': 10, 'family_guarded': 101}


def load_model():
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    cfg = ckpt['config']; L = cfg['prefix_length']
    m = CollatzTransformer(input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
                           num_layers=cfg['num_layers'], num_classes=TARGETS,
                           dropout=0.0, max_len=L+4).to(DEVICE)
    m.load_state_dict(ckpt['model_state_dict']); m.eval()
    return m, L


def main():
    t0 = time.time()
    print(f"checkpoint: {CKPT}", flush=True)
    model, L = load_model()
    feats = pd.read_parquet("data/features_final.parquet",
                            columns=['odd_start', 'family_guarded', 'bit_length'])
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top_k = set(fam_map['top_k_families']); OTHER = fam_map['other_id']
    label_map = {old: i for i, old in enumerate(sorted(top_k))}
    family_mapped = np.array([label_map.get(int(v), OTHER) for v in feats['family_guarded'].values], dtype=np.int64)
    anchor_arr = np.fromiter(set(json.load(open("data/anchor_vocabulary.json"))['anchors']), dtype=np.int64)

    sp = np.load("data/splits/bitlength.npz")
    train_idx = sp['train']; test_idx = sp['test']
    train_odd = set(feats['odd_start'].values[train_idx].tolist())
    print(f"train odd-parts: {len(train_odd):,}", flush=True)

    chunk = 100_000
    fam_p = []; fam_y = []; novel = []; visible = []
    test_sorted = np.sort(test_idx)
    for cid in np.unique(test_sorted // chunk):
        m_ = (test_sorted // chunk) == cid
        gidx = test_sorted[m_]; lidx = gidx % chunk
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub = cdf.iloc[lidx]
        ocols = [f'orbit_prefix_{i}' for i in range(L)]
        orb = pd.to_numeric(pd.Series(sub[ocols].to_numpy().ravel()), errors='coerce').to_numpy().reshape(len(sub), L)
        vis = np.isin(np.where(np.isfinite(orb), orb, -1).astype(np.int64), anchor_arr).any(axis=1)
        tok, msk = tokenize_batch_from_df(sub, L)
        with torch.no_grad():
            fp = []
            for i in range(0, len(tok), 4096):
                t = torch.from_numpy(tok[i:i+4096]).to(DEVICE); mm = torch.from_numpy(msk[i:i+4096]).to(DEVICE)
                lg = model(t, mm)
                fp.append(lg['family_guarded'].argmax(-1).cpu().numpy())
        fam_p.append(np.concatenate(fp))
        fam_y.append(family_mapped[gidx])
        novel.append(np.array([feats['odd_start'].values[g] not in train_odd for g in gidx]))
        visible.append(vis)
        del cdf, sub, orb
    fam_p = np.concatenate(fam_p); fam_y = np.concatenate(fam_y)
    novel = np.concatenate(novel); visible = np.concatenate(visible)

    cells = {
        'novel_hidden':  novel & ~visible,
        'novel_visible': novel & visible,
        'shared_hidden': ~novel & ~visible,
        'shared_visible': ~novel & visible,
        'novel_all':     novel,
        'all':           np.ones(len(novel), dtype=bool),
    }
    out = {'split': 'bitlength_holdout_test', 'checkpoint': str(CKPT),
           'n': int(len(novel)),
           'pct_novel': round(float(novel.mean()), 4),
           'pct_anchor_visible': round(float(visible.mean()), 4)}
    for name, mask in cells.items():
        if mask.sum() == 0:
            continue
        f1 = f1_score(fam_y[mask], fam_p[mask], average='macro', zero_division=0)
        out[name] = {'n': int(mask.sum()), 'macro_f1': round(float(f1), 4)}
        print(f"  {name}: n={int(mask.sum()):,} F1={f1:.4f}", flush=True)

    (RESULTS_DIR/"novel_x_anchor_oodfix.json").write_text(json.dumps(out, indent=2))
    print(f"\n@@@RESULT@@@\n{json.dumps(out, indent=2)}\nDONE total {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
