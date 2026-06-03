#!/usr/bin/env python3
"""
Bootstrap 95% CIs for the headline family/altitude numbers.

Reuses the committed transformer checkpoint and the existing eval logic. Computes
test-set predictions once per split, then bootstraps the macro-F1 (resampling test
instances with replacement, 1000 reps, seed 42) to get a 95% percentile CI for:
  - family, random split
  - family, BL-holdout (all)
  - family, BL-holdout novel-orbit AND anchor-hidden (the doubly-controlled cell)
  - max-altitude residual, random split (and the XGBoost large-OOD reference is
    already a separate artifact; we add the transformer/large-OOD MA here too)

Bootstrapping predictions (not retraining) gives test-set sampling uncertainty.
Saves results/transformer/bootstrap_cis.json.
"""
import json, time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import f1_score

from tokenizer import tokenize_batch_from_df
from transformer_model import CollatzTransformer

OUT = Path("results/transformer/bootstrap_cis.json")
CKPT = Path("checkpoints/transformer/best_model.pt")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGETS = {'stopping_time_residual_decile': 10, 'max_altitude_log2_residual_decile': 10, 'family_guarded': 101}
N_BOOT = 1000
TEST_SUB = 300_000          # cap per split for tractable bootstrap
RNG = np.random.RandomState(42)


def load_model():
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    cfg = ckpt['config']; L = cfg['prefix_length']
    m = CollatzTransformer(input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
                           num_layers=cfg['num_layers'], num_classes=TARGETS, dropout=0.0, max_len=L+4).to(DEVICE)
    m.load_state_dict(ckpt['model_state_dict']); m.eval()
    return m, L


def predict_split(model, L, split, feats, family_mapped, anchor_arr, train_odd):
    sp = np.load(f"data/splits/{split}.npz"); test_idx = sp['test']
    if len(test_idx) > TEST_SUB:
        test_idx = test_idx[RNG.choice(len(test_idx), TEST_SUB, replace=False)]
    chunk = 100_000
    fam_p=[]; fam_y=[]; ma_p=[]; ma_y=[]; novel=[]; visible=[]
    for cid in np.unique(test_idx // chunk):
        m_ = (test_idx // chunk) == cid
        gidx = test_idx[m_]; lidx = gidx % chunk
        cdf = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub = cdf.iloc[lidx]
        ocols = [f'orbit_prefix_{i}' for i in range(L)]
        orb = pd.to_numeric(pd.Series(sub[ocols].to_numpy().ravel()), errors='coerce').to_numpy().reshape(len(sub), L)
        vis = np.isin(np.where(np.isfinite(orb), orb, -1).astype(np.int64), anchor_arr).any(axis=1)
        tok, msk = tokenize_batch_from_df(sub, L)
        with torch.no_grad():
            fp=[]; mp=[]
            for i in range(0, len(tok), 1024):
                t = torch.from_numpy(tok[i:i+1024]).to(DEVICE); mm = torch.from_numpy(msk[i:i+1024]).to(DEVICE)
                lg = model(t, mm)
                fp.append(lg['family_guarded'].argmax(-1).cpu().numpy())
                mp.append(lg['max_altitude_log2_residual_decile'].argmax(-1).cpu().numpy())
            fam_p.append(np.concatenate(fp)); ma_p.append(np.concatenate(mp))
        fam_y.append(family_mapped[gidx])
        ma_y.append(feats['max_altitude_log2_residual_decile'].values[gidx].astype(np.int64))
        visible.append(vis)
        novel.append(np.array([feats['odd_start'].values[g] not in train_odd for g in gidx]))
        del cdf, sub
    return (np.concatenate(fam_p), np.concatenate(fam_y), np.concatenate(ma_p),
            np.concatenate(ma_y), np.concatenate(novel), np.concatenate(visible))


def boot_ci(y, p, n_boot=N_BOOT):
    pt = float(f1_score(y, p, average='macro', zero_division=0))
    n = len(y); rng = np.random.RandomState(42); vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        vals.append(f1_score(y[idx], p[idx], average='macro', zero_division=0))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {'macro_f1': round(pt, 4), 'ci95_lo': round(float(lo), 4), 'ci95_hi': round(float(hi), 4), 'n': int(n)}


def main():
    t0 = time.time()
    model, L = load_model()
    feats = pd.read_parquet("data/features_final.parquet",
                            columns=['odd_start', 'family_guarded', 'max_altitude_log2_residual_decile'])
    fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
    top_k = set(fam_map['top_k_families']); OTHER = fam_map['other_id']
    label_map = {old: i for i, old in enumerate(sorted(top_k))}
    family_mapped = np.array([label_map.get(int(v), OTHER) for v in feats['family_guarded'].values], dtype=np.int64)
    anchor_arr = np.fromiter(set(json.load(open("data/anchor_vocabulary.json"))['anchors']), dtype=np.int64)

    out = {'n_boot': N_BOOT, 'test_subsample': TEST_SUB}

    # random split: family + MA
    rtr = np.load("data/splits/random.npz")['train']
    train_odd_r = set(feats['odd_start'].values[rtr[:1]].tolist())  # random split: all orbits "seen" notion n/a
    fp, fy, mp, my, nov, vis = predict_split(model, L, 'random', feats, family_mapped, anchor_arr, set())
    out['family_random'] = boot_ci(fy, fp)
    out['max_altitude_random'] = boot_ci(my, mp)
    print("random done", flush=True)

    # BL-holdout: family all + doubly-controlled cell
    bl_train_odd = set(feats['odd_start'].values[np.load("data/splits/bitlength.npz")['train']].tolist())
    fp, fy, mp, my, nov, vis = predict_split(model, L, 'bitlength', feats, family_mapped, anchor_arr, bl_train_odd)
    out['family_bl_all'] = boot_ci(fy, fp)
    cell = nov & ~vis
    out['family_bl_novel_hidden'] = boot_ci(fy[cell], fp[cell])
    out['family_bl_novel_hidden']['note'] = 'doubly-controlled: novel orbit AND anchor hidden'
    print("bitlength done", flush=True)

    OUT.write_text(json.dumps(out, indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(out, indent=2)); print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
