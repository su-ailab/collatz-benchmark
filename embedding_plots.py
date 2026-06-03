#!/usr/bin/env python3
"""
Embedding visualizations.
t-SNE and UMAP on transformer embeddings colored by various labels.
"""

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from tokenizer import tokenize_batch_from_df
from transformer_model import CollatzTransformer

RESULTS_DIR = Path("results/transformer")
FIG_DIR = Path("figures/embeddings")
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = {
    'stopping_time_residual_decile': 10,
    'max_altitude_log2_residual_decile': 10,
    'family_guarded': 101,
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 150,
})

# Colorblind-friendly palette
CB_COLORS = ['#377eb8', '#ff7f00', '#4daf4a', '#f781bf', '#a65628',
             '#984ea3', '#999999', '#e41a1c', '#dede00', '#66c2a5']


def load_model():
    ckpt = torch.load(Path("checkpoints/transformer/best_model.pt"),
                      map_location=DEVICE, weights_only=False)
    cfg = ckpt['config']
    model = CollatzTransformer(
        input_dim=5, d_model=cfg['d_model'], nhead=cfg['nhead'],
        num_layers=cfg['num_layers'], num_classes=TARGETS,
        dropout=0.0, max_len=cfg['prefix_length'] + 4,
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, cfg['prefix_length']


def get_embeddings(model, tokens, masks, batch_size=1024):
    all_emb = []
    with torch.no_grad():
        for i in range(0, len(tokens), batch_size):
            t = torch.from_numpy(tokens[i:i+batch_size]).to(DEVICE)
            m = torch.from_numpy(masks[i:i+batch_size]).to(DEVICE)
            emb = model.get_embeddings(t, m)
            all_emb.append(emb.cpu().numpy())
    return np.concatenate(all_emb)


def main():
    print("Loading model...", flush=True)
    model, prefix_length = load_model()

    print("Loading data...", flush=True)
    features_df = pd.read_parquet("data/features_final.parquet")

    # Family mapping
    with open("results/xgboost/family_label_mapping.json") as f:
        fam_map = json.load(f)
    top_k_set = set(fam_map['top_k_families'])
    label_map = {old: i for i, old in enumerate(sorted(top_k_set))}
    OTHER_ID = fam_map['other_id']

    # Subsample 10K for t-SNE (stratified by family)
    rng = np.random.RandomState(42)
    n_sample = 10_000

    # Get indices from different families
    family_raw = features_df['family_guarded'].values
    family_mapped = np.array([label_map.get(int(v), OTHER_ID) for v in family_raw])

    # Stratify: take from top-10 families + Other
    top_10_fams = sorted(top_k_set)[:10]
    top_10_ids = [label_map[f] for f in top_10_fams]

    selected = []
    per_group = n_sample // 11  # 10 families + Other
    for fid in top_10_ids:
        candidates = np.where(family_mapped == fid)[0]
        chosen = rng.choice(candidates, min(per_group, len(candidates)), replace=False)
        selected.append(chosen)
    # Other
    other_candidates = np.where(family_mapped == OTHER_ID)[0]
    chosen = rng.choice(other_candidates, min(per_group, len(other_candidates)), replace=False)
    selected.append(chosen)
    selected = np.concatenate(selected)
    rng.shuffle(selected)

    print(f"Selected {len(selected):,} samples for embedding", flush=True)

    # Tokenize
    chunk_size = 100_000
    chunk_ids = np.unique(selected // chunk_size)
    all_tokens, all_masks = [], []
    all_order = []
    for cid in chunk_ids:
        mask = (selected // chunk_size) == cid
        local = selected[mask] % chunk_size
        df = pd.read_parquet(f"data/orbits/chunk_{cid:04d}.parquet")
        t, m = tokenize_batch_from_df(df.iloc[local], prefix_length)
        all_tokens.append(t)
        all_masks.append(m)
        all_order.append(selected[mask])
        del df
    tokens = np.concatenate(all_tokens)
    masks = np.concatenate(all_masks)
    order = np.concatenate(all_order)

    # Get embeddings
    print("Computing embeddings...", flush=True)
    embeddings = get_embeddings(model, tokens, masks)
    print(f"Embeddings shape: {embeddings.shape}", flush=True)

    # Save raw embeddings
    np.savez(RESULTS_DIR / "embeddings_10k.npz",
             embeddings=embeddings, indices=order)

    # Labels for coloring
    labels = {
        'family': family_mapped[order],
        'bit_length': features_df.iloc[order]['bit_length'].values,
        'st_decile': features_df.iloc[order]['stopping_time_residual_decile'].values,
        'ma_decile': features_df.iloc[order]['max_altitude_log2_residual_decile'].values,
    }

    # t-SNE
    print("Running t-SNE...", flush=True)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    emb_2d = tsne.fit_transform(embeddings)

    # Save t-SNE coordinates
    np.savez(RESULTS_DIR / "tsne_10k.npz", tsne=emb_2d, indices=order)

    # ============================================================
    # Plot 1: Color by family (top 10 + Other)
    # ============================================================
    print("Plotting by family...", flush=True)
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot "Other" first (background)
    other_mask = labels['family'] == OTHER_ID
    ax.scatter(emb_2d[other_mask, 0], emb_2d[other_mask, 1],
               c='#cccccc', s=3, alpha=0.3, label='Other', rasterized=True)

    # Top 10 families
    for i, fid in enumerate(top_10_ids):
        fam_mask = labels['family'] == fid
        fam_name = top_10_fams[i]
        ax.scatter(emb_2d[fam_mask, 0], emb_2d[fam_mask, 1],
                   c=CB_COLORS[i], s=8, alpha=0.7, label=f'Family {fam_name}',
                   rasterized=True)

    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title('Transformer Embeddings — Colored by Family')
    ax.legend(markerscale=3, fontsize=9, loc='best', ncol=2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "tsne_family.pdf", bbox_inches='tight')
    fig.savefig(FIG_DIR / "tsne_family.png", bbox_inches='tight')
    plt.close()

    # ============================================================
    # Plot 2: Color by bit-length
    # ============================================================
    print("Plotting by bit-length...", flush=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels['bit_length'],
                    s=3, alpha=0.5, cmap='viridis', rasterized=True)
    plt.colorbar(sc, ax=ax, label='Bit Length')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title('Transformer Embeddings — Colored by Bit Length')
    plt.tight_layout()
    fig.savefig(FIG_DIR / "tsne_bitlength.pdf", bbox_inches='tight')
    fig.savefig(FIG_DIR / "tsne_bitlength.png", bbox_inches='tight')
    plt.close()

    # ============================================================
    # Plot 3: Color by stopping time residual decile
    # ============================================================
    print("Plotting by ST decile...", flush=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels['st_decile'],
                    s=3, alpha=0.5, cmap='RdYlBu_r', rasterized=True)
    plt.colorbar(sc, ax=ax, label='ST Residual Decile')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title('Transformer Embeddings — Colored by Stopping Time Decile')
    plt.tight_layout()
    fig.savefig(FIG_DIR / "tsne_st_decile.pdf", bbox_inches='tight')
    fig.savefig(FIG_DIR / "tsne_st_decile.png", bbox_inches='tight')
    plt.close()

    # ============================================================
    # Plot 4: Color by max altitude residual decile
    # ============================================================
    print("Plotting by MA decile...", flush=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels['ma_decile'],
                    s=3, alpha=0.5, cmap='RdYlBu_r', rasterized=True)
    plt.colorbar(sc, ax=ax, label='MA Residual Decile')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title('Transformer Embeddings — Colored by Max Altitude Decile')
    plt.tight_layout()
    fig.savefig(FIG_DIR / "tsne_ma_decile.pdf", bbox_inches='tight')
    fig.savefig(FIG_DIR / "tsne_ma_decile.png", bbox_inches='tight')
    plt.close()

    print(f"\nSaved all plots to {FIG_DIR}/")
    print("Done.", flush=True)


if __name__ == '__main__':
    main()
