#!/usr/bin/env python3
"""
Recompute the Large-OOD (24-40 bit) column under the CANONICAL poly2 residualizer,
so it is consistent with the in-distribution residual labels (residual_targets.json).

The old ood_pilot.py used a degree-1 residualizer + np.digitize WITHOUT the -1 offset,
which inflated XGBoost MA to 0.617. Here we use the exact poly2 coeffs + boundaries from
results/residual_targets.json (same labels the models were trained against), with the
correct digitize offset, for: XGBoost (random model), transformer (random model), LSTM
(random model). Family is unchanged (intrinsic anchor).

Writes results/large_ood_poly2.json.
"""
import json, numpy as np, pandas as pd, torch
import xgboost as xgb
from pathlib import Path
from sklearn.metrics import f1_score, balanced_accuracy_score
from tokenizer import CONFIG as TOK
from transformer_model import CollatzTransformer
from train_lstm import CollatzLSTM

FEATS = ['bit_length','log2_n','hamming_weight','trailing_zeros','longest_run_ones',
         'mod_4','mod_8','mod_16','mod_32','mod_3','mod_9','mod_27','v2_3n_plus_1']
TARGETS = {'stopping_time_residual_decile':10,'max_altitude_log2_residual_decile':10,'family_guarded':101}
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")
res = json.load(open("results/residual_targets.json"))

def poly2_decile(target_key, raw_col):
    p2 = res[f'{target_key}_regression']['poly2']
    c1, c2 = p2['coefficients']; b0 = p2['intercept']
    bounds = res[f'{target_key}_deciles']['boundaries']
    bl = ood['bit_length'].values.astype(np.float64)
    expected = b0 + c1*bl + c2*bl*bl
    resid = ood[raw_col].values.astype(np.float64) - expected
    return np.clip(np.digitize(resid, bounds), 0, 9).astype(int)  # boundaries are 9 inner cut points -> 0..9

y_st = poly2_decile('stopping_time', 'stopping_time')
y_ma = poly2_decile('max_altitude_log2', 'max_altitude_log2')

# family labels (intrinsic)
fam_map = json.load(open("results/xgboost/family_label_mapping.json"))
top_k = set(fam_map['top_k_families']); OTHER = fam_map['other_id']
lm = {old:i for i,old in enumerate(sorted(top_k))}
y_fam = np.array([lm.get(int(v), OTHER) for v in ood['coalescence_anchor'].values], dtype=np.int64)

labels = {'stopping_time_residual_decile':y_st,'max_altitude_log2_residual_decile':y_ma,'family_guarded':y_fam}
out = {'note':'Large-OOD (24-40 bit) under canonical poly2 residualizer; consistent with residual_targets.json',
       'decile_dist': {'ST': np.bincount(y_st,minlength=10).tolist(), 'MA': np.bincount(y_ma,minlength=10).tolist()}}

# ---- XGBoost (random-split models) ----
X = ood[FEATS].values.astype(np.float32); dm = xgb.DMatrix(X)
xgb_res = {}
for tgt, short in [('stopping_time_residual_decile','stop_res_decile'),
                   ('max_altitude_log2_residual_decile','max_alt_res_decile')]:
    bm = xgb.Booster(); bm.load_model(f"results/xgboost/model_{short}_random.json")
    pr = bm.predict(dm); yp = pr.astype(int) if pr.ndim==1 else np.argmax(pr,1)
    xgb_res[tgt] = round(float(f1_score(labels[tgt], yp, average='macro', zero_division=0)),4)
out['xgboost'] = xgb_res
print("XGBoost Large-OOD poly2:", xgb_res, flush=True)

# ---- deep models (random-split): tokenize OOD by recomputing odd-only prefix ----
def odd_prefix(n, L=20):
    x = n
    while x % 2 == 0 and x > 0: x //= 2
    orb=[]; v2=[]
    for _ in range(L):
        if x<=0: break
        orb.append(x)
        y=3*x+1; v=0
        while y%2==0: y//=2; v+=1
        v2.append(v); x=y
        if x==1: orb.append(1); v2.append(0); break
    while len(orb)<L: orb.append(0)
    while len(v2)<L: v2.append(0)
    return orb[:L], v2[:L]

L=20; N=len(ood)
tok=np.zeros((N,L,TOK['features_per_token']),dtype=np.float32); msk=np.zeros((N,L),dtype=np.float32)
nstr = ood['n_str'].values
for i in range(N):
    orb,v2=odd_prefix(int(nstr[i]),L)
    for j in range(L):
        val=orb[j]
        if val<=0: break
        msk[i,j]=1.0
        tok[i,j,0]=np.log2(val); tok[i,j,1]=(val%8)/7.0; tok[i,j,2]=min(v2[j],20)/20.0
        bl=val.bit_length(); tok[i,j,3]=bl/40.0; tok[i,j,4]=bin(val).count('1')/bl
    if (i+1)%10000==0: print(f"  tok {i+1}/{N}", flush=True)

def deep_eval(kind, ckpt):
    c=torch.load(ckpt, map_location=DEV, weights_only=False)
    if kind=='transformer':
        m=CollatzTransformer(input_dim=5,d_model=128,nhead=4,num_layers=4,num_classes=TARGETS,dropout=0.0,max_len=24).to(DEV)
    else:
        m=CollatzLSTM(input_dim=5,hidden_dim=128,num_layers=2,num_classes=TARGETS,dropout=0.0,bidirectional=True).to(DEV)
    m.load_state_dict(c['model_state_dict']); m.eval()
    preds={k:[] for k in TARGETS}
    with torch.no_grad():
        for i in range(0,N,2048):
            o=m(torch.from_numpy(tok[i:i+2048]).to(DEV), torch.from_numpy(msk[i:i+2048]).to(DEV))
            for k in TARGETS: preds[k].append(o[k].argmax(-1).cpu().numpy())
    r={}
    for k in TARGETS:
        p=np.concatenate(preds[k])
        r[k]=round(float(f1_score(labels[k], p, average='macro', zero_division=0)),4)
    return r

out['transformer']=deep_eval('transformer','checkpoints/transformer/best_model.pt')
print("Transformer Large-OOD poly2:", out['transformer'], flush=True)
out['lstm']=deep_eval('lstm','checkpoints/lstm/best_model.pt')
print("LSTM Large-OOD poly2:", out['lstm'], flush=True)

Path("results/large_ood_poly2.json").write_text(json.dumps(out,indent=2))
print("\n@@@RESULT@@@\n"+json.dumps(out,indent=2)+"\nDONE", flush=True)
