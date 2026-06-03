#!/usr/bin/env python3
"""
Nearest-neighbor case studies in embedding space.
Find pairs of numbers far apart in N but close in representation.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_distances

RESULTS_DIR = Path("results/transformer")

print("Loading embeddings and features...", flush=True)
emb_data = np.load(RESULTS_DIR / "embeddings_10k.npz")
embeddings = emb_data['embeddings']
indices = emb_data['indices']

features_df = pd.read_parquet("data/features_final.parquet")
sub_df = features_df.iloc[indices].reset_index(drop=True)

# Family mapping
with open("results/xgboost/family_label_mapping.json") as f:
    fam_map = json.load(f)
top_k_set = set(fam_map['top_k_families'])
label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
OTHER_ID = fam_map['other_id']
family_mapped = np.array([label_map.get(int(v), OTHER_ID)
                          for v in sub_df['family_guarded'].values])

# Compute pairwise cosine distances (on a subsample to keep memory manageable)
rng = np.random.RandomState(42)
n_sub = 2000
sub_idx = rng.choice(len(embeddings), n_sub, replace=False)
emb_sub = embeddings[sub_idx]
df_sub = sub_df.iloc[sub_idx].reset_index(drop=True)
fam_sub = family_mapped[sub_idx]

print("Computing pairwise distances...", flush=True)
dists = cosine_distances(emb_sub)

# Find pairs: close in embedding but far in N
n_values = df_sub['n'].values
bl_values = df_sub['bit_length'].values

# Mask diagonal
np.fill_diagonal(dists, 999)

# Find top-20 closest pairs with bit-length difference >= 5
cases = []
flat_idx = np.argsort(dists.ravel())

for idx in flat_idx[:10000]:
    i, j = divmod(idx, n_sub)
    if i >= j:
        continue
    bl_diff = abs(int(bl_values[i]) - int(bl_values[j]))
    if bl_diff >= 5:
        cases.append({
            'n_i': int(n_values[i]),
            'n_j': int(n_values[j]),
            'bl_i': int(bl_values[i]),
            'bl_j': int(bl_values[j]),
            'bl_diff': bl_diff,
            'family_i': int(fam_sub[i]),
            'family_j': int(fam_sub[j]),
            'same_family': bool(fam_sub[i] == fam_sub[j]),
            'cosine_dist': round(float(dists[i, j]), 6),
            'st_i': int(df_sub.iloc[i]['stopping_time']),
            'st_j': int(df_sub.iloc[j]['stopping_time']),
            'coalescence_i': int(df_sub.iloc[i]['family_guarded']),
            'coalescence_j': int(df_sub.iloc[j]['family_guarded']),
        })
        if len(cases) >= 20:
            break

print(f"\nFound {len(cases)} cross-scale neighbor pairs (BL diff >= 5)")
print(f"\n{'n_i':>10} (BL={'':<2}) <-> {'n_j':>10} (BL={'':<2}) | dist | same_fam")
print("-" * 70)
for c in cases[:10]:
    print(f"{c['n_i']:>10} (BL={c['bl_i']:<2}) <-> {c['n_j']:>10} (BL={c['bl_j']:<2}) | "
          f"{c['cosine_dist']:.4f} | {c['same_family']}  "
          f"(fam {c['coalescence_i']} / {c['coalescence_j']})")

# Statistics
same_fam_count = sum(1 for c in cases if c['same_family'])
print(f"\nSame family: {same_fam_count}/{len(cases)} = {same_fam_count/len(cases):.1%}")

# Save
out_path = RESULTS_DIR / "nearest_neighbor_cases.json"
with open(out_path, 'w') as f:
    json.dump({
        'description': 'Nearest neighbors in embedding space with bit-length difference >= 5',
        'n_cases': len(cases),
        'same_family_fraction': round(same_fam_count / max(len(cases), 1), 4),
        'cases': cases,
    }, f, indent=2)
print(f"\nSaved to {out_path}")
