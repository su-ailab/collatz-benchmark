#!/usr/bin/env python3
"""
Per-class breakdown of the 101-class family macro-F1.

'Other' is 86% of the data and the 100 named families are each ~0.14%, so a single
101-class macro-F1 is hard to interpret. This recomputes the transformer's RANDOM-split
family prediction and reports:
  - overall macro-F1 + balanced accuracy (sanity vs all_splits_results.json: 0.732 / 0.607)
  - F1 on the 'Other' class alone
  - mean F1 over the 100 named families
  - F1 bucketed by family size (are scores carried by a few large families?)

Saves results/transformer/family_metric_breakdown.json.
"""
import json, time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import f1_score, balanced_accuracy_score

from tokenizer import tokenize_batch_from_df
from transformer_model import CollatzTransformer

OUT = Path("results/transformer/family_metric_breakdown.json")
CKPT = Path("checkpoints/transformer/best_model.pt")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGETS = {'stopping_time_residual_decile':10,'max_altitude_log2_residual_decile':10,'family_guarded':101}
SUB = 1_000_000   # full random test is 1M; use all


def main():
    t0=time.time()
    ckpt=torch.load(CKPT, map_location=DEVICE, weights_only=False); cfg=ckpt['config']; L=cfg['prefix_length']
    model=CollatzTransformer(input_dim=5,d_model=cfg['d_model'],nhead=cfg['nhead'],
                             num_layers=cfg['num_layers'],num_classes=TARGETS,dropout=0.0,max_len=L+4).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()

    feats=pd.read_parquet("data/features_final.parquet", columns=['family_guarded'])
    fam_map=json.load(open("results/xgboost/family_label_mapping.json"))
    top=sorted(int(x) for x in fam_map['top_k_families']); OTHER=int(fam_map['other_id'])
    label_map={old:i for i,old in enumerate(top)}
    y_all=np.array([label_map.get(int(v),OTHER) for v in feats['family_guarded'].values],dtype=np.int64)

    # family sizes (full dataset) per mapped class, for size-bucketing
    sizes=pd.Series(y_all).value_counts().to_dict()

    sp=np.load("data/splits/random.npz"); test_idx=sp['test']
    print(f"random test {len(test_idx):,}", flush=True)

    chunk=100_000; preds=[]; labels=[]
    cids=np.unique(test_idx//chunk)
    for ci,cid in enumerate(cids):
        m=(test_idx//chunk)==cid; gidx=test_idx[m]; lidx=gidx%chunk
        cdf=pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet"); sub=cdf.iloc[lidx]
        tok,msk=tokenize_batch_from_df(sub,L)
        with torch.no_grad():
            pc=[]
            for i in range(0,len(tok),1024):
                t=torch.from_numpy(tok[i:i+1024]).to(DEVICE); mm=torch.from_numpy(msk[i:i+1024]).to(DEVICE)
                pc.append(model(t,mm)['family_guarded'].argmax(-1).cpu().numpy())
            preds.append(np.concatenate(pc))
        labels.append(y_all[gidx]); del cdf,sub
        if (ci+1)%2==0: print(f"  {ci+1}/{len(cids)}",flush=True)
    preds=np.concatenate(preds); labels=np.concatenate(labels)

    macro=f1_score(labels,preds,average='macro',zero_division=0)
    bal=balanced_accuracy_score(labels,preds)
    per=f1_score(labels,preds,average=None,labels=list(range(101)),zero_division=0)
    other_f1=float(per[OTHER])
    named_idx=[i for i in range(101) if i!=OTHER]
    named_mean=float(np.mean(per[named_idx]))

    # F1 vs family size buckets (named families only)
    buckets={'<1k':[], '1k-5k':[], '5k-15k':[], '>=15k':[]}
    for i in named_idx:
        s=sizes.get(i,0); f=float(per[i])
        if s<1000: buckets['<1k'].append(f)
        elif s<5000: buckets['1k-5k'].append(f)
        elif s<15000: buckets['5k-15k'].append(f)
        else: buckets['>=15k'].append(f)
    bucket_summary={k:{'n_families':len(v),'mean_f1':round(float(np.mean(v)),4) if v else None} for k,v in buckets.items()}

    res={
        'task':'family_guarded 101-class, transformer L=20, RANDOM split test',
        'n_test':int(len(labels)),
        'overall_macro_f1':round(float(macro),4),
        'overall_balanced_accuracy':round(float(bal),4),
        'other_class_share':round(float((labels==OTHER).mean()),4),
        'other_class_f1':round(other_f1,4),
        'named_families_mean_f1':round(named_mean,4),
        'f1_by_family_size':bucket_summary,
        'sanity_vs_all_splits_json':{'macro_f1':0.7318,'balanced_accuracy':0.6072},
    }
    OUT.write_text(json.dumps(res,indent=2))
    print("\n@@@RESULT@@@"); print(json.dumps(res,indent=2)); print(f"total {time.time()-t0:.0f}s",flush=True)


if __name__=='__main__':
    main()
