#!/usr/bin/env python3
"""
Exploratory Data Analysis
Generates all EDA plots for the Collatz dataset.
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

# ── Settings ──
FIG_DIR = Path("figures/eda")
FIG_DIR.mkdir(parents=True, exist_ok=True)
FONT_LABEL = 14
FONT_TICK = 12
plt.rcParams.update({
    'font.size': FONT_TICK,
    'axes.labelsize': FONT_LABEL,
    'axes.titlesize': FONT_LABEL,
    'xtick.labelsize': FONT_TICK,
    'ytick.labelsize': FONT_TICK,
})

# Colorblind-friendly palette (Wong 2011)
COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9',
          '#D55E00', '#F0E442', '#999999']

print("Loading data...", flush=True)
df = pd.read_parquet("data/features_final.parquet")
print(f"  {len(df):,} rows, {len(df.columns)} columns")

# Load splits
splits_data = {}
for name in ['random', 'bitlength', 'residue']:
    d = np.load(f"data/splits/{name}.npz")
    splits_data[name] = {k: d[k] for k in d.files}

# ══════════════════════════════════════════════════
# 1. Family label distribution (after guardrails)
# ══════════════════════════════════════════════════
print("\n1. Family label distribution...", flush=True)
fam = df['family_guarded'].values
fam_counts = Counter(fam.tolist())
n_families = len(fam_counts)

# Sort by count descending
sorted_fam = sorted(fam_counts.items(), key=lambda x: -x[1])
counts_arr = np.array([c for _, c in sorted_fam])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: rank-frequency (log-log)
ax = axes[0]
ranks = np.arange(1, len(counts_arr) + 1)
ax.plot(ranks, counts_arr, color=COLORS[0], linewidth=1.5)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Family rank')
ax.set_ylabel('Count')
ax.set_title(f'Family rank-frequency ({n_families} families)')
ax.grid(True, alpha=0.3)

# Right: CDF of family sizes
ax = axes[1]
cumfrac = np.cumsum(counts_arr) / counts_arr.sum()
ax.plot(ranks, cumfrac, color=COLORS[1], linewidth=1.5)
ax.set_xscale('log')
ax.set_xlabel('Number of families (ranked)')
ax.set_ylabel('Cumulative fraction of data')
ax.set_title('Family size CDF')
ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / "family_distribution.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "family_distribution.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# Top/bottom family stats
print(f"  Total families: {n_families}")
print(f"  Largest family: anchor={sorted_fam[0][0]}, count={sorted_fam[0][1]} ({sorted_fam[0][1]/len(df)*100:.2f}%)")
print(f"  Smallest family: anchor={sorted_fam[-1][0]}, count={sorted_fam[-1][1]}")
print(f"  Median family size: {int(np.median(counts_arr))}")
other_count = fam_counts.get(-1, 0)
if other_count > 0:
    print(f"  'Other' bucket (anchor=-1): {other_count} ({other_count/len(df)*100:.2f}%)")

# ══════════════════════════════════════════════════
# 2. Stopping time & max altitude distributions
# ══════════════════════════════════════════════════
print("\n2. Stopping time & max altitude distributions...", flush=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Stopping time
ax = axes[0, 0]
ax.hist(df['stopping_time'].values, bins=100, color=COLORS[0], alpha=0.8, edgecolor='none')
ax.set_xlabel('Odd stopping time')
ax.set_ylabel('Count')
ax.set_title('Stopping time distribution')

# Max altitude (log2)
ax = axes[0, 1]
ax.hist(df['max_altitude_log2'].values, bins=100, color=COLORS[1], alpha=0.8, edgecolor='none')
ax.set_xlabel('Max altitude (log2)')
ax.set_ylabel('Count')
ax.set_title('Max altitude (log2) distribution')

# Stopping time residual
ax = axes[1, 0]
ax.hist(df['stopping_time_residual'].values, bins=100, color=COLORS[2], alpha=0.8, edgecolor='none')
ax.set_xlabel('Stopping time residual')
ax.set_ylabel('Count')
ax.set_title('Stopping time residual distribution')

# Max altitude residual
ax = axes[1, 1]
ax.hist(df['max_altitude_log2_residual'].values, bins=100, color=COLORS[3], alpha=0.8, edgecolor='none')
ax.set_xlabel('Max altitude residual')
ax.set_ylabel('Count')
ax.set_title('Max altitude (log2) residual distribution')

plt.tight_layout()
fig.savefig(FIG_DIR / "target_distributions.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "target_distributions.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# ══════════════════════════════════════════════════
# 3. Residual decile balance
# ══════════════════════════════════════════════════
print("\n3. Residual decile balance...", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for i, (col, title) in enumerate([
    ('stopping_time_residual_decile', 'Stopping time residual decile'),
    ('max_altitude_log2_residual_decile', 'Max altitude residual decile'),
]):
    ax = axes[i]
    vals = df[col].values
    decile_counts = np.bincount(vals, minlength=10)
    bars = ax.bar(range(10), decile_counts / len(df) * 100, color=COLORS[i], alpha=0.8)
    ax.axhline(10.0, color='red', linestyle='--', alpha=0.5, label='Ideal 10%')
    ax.set_xlabel('Decile')
    ax.set_ylabel('Percentage')
    ax.set_title(title)
    ax.set_xticks(range(10))
    ax.legend()

plt.tight_layout()
fig.savefig(FIG_DIR / "residual_decile_balance.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "residual_decile_balance.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# ══════════════════════════════════════════════════
# 4. Feature correlations
# ══════════════════════════════════════════════════
print("\n4. Feature correlations...", flush=True)

feature_cols = [
    'bit_length', 'log2_n', 'hamming_weight', 'trailing_zeros',
    'longest_run_ones', 'mod_3', 'mod_9', 'mod_27',
    'v2_3n_plus_1', 'stopping_time', 'max_altitude_log2',
    'coalescence_depth',
    'stopping_time_residual', 'max_altitude_log2_residual',
]

# Subsample for correlation computation
rng = np.random.RandomState(42)
idx = rng.choice(len(df), size=500_000, replace=False)
sub = df.iloc[idx][feature_cols]

corr = sub.corr()

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(feature_cols)))
ax.set_yticks(range(len(feature_cols)))
short_names = [c.replace('_residual', '_res').replace('max_altitude_log2', 'max_alt')
               .replace('stopping_time', 'stop_t').replace('coalescence_', 'coal_')
               .replace('longest_run_ones', 'lro').replace('hamming_weight', 'hw')
               .replace('trailing_zeros', 'tz').replace('bit_length', 'bl')
               .replace('v2_3n_plus_1', 'v2')
               for c in feature_cols]
ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=10)
ax.set_yticklabels(short_names, fontsize=10)
ax.set_title('Feature correlation matrix')
plt.colorbar(im, ax=ax, shrink=0.8)

plt.tight_layout()
fig.savefig(FIG_DIR / "feature_correlations.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "feature_correlations.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# Print key correlations
print("  Key correlations with stopping_time_residual:")
for c in feature_cols:
    if c not in ('stopping_time_residual', 'max_altitude_log2_residual'):
        r = corr.loc['stopping_time_residual', c]
        if abs(r) > 0.1:
            print(f"    {c}: {r:.3f}")

# ══════════════════════════════════════════════════
# 5. Anchor hit distribution
# ══════════════════════════════════════════════════
print("\n5. Anchor hit (coalescence) distribution...", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Coalescence depth distribution
ax = axes[0]
ax.hist(df['coalescence_depth'].values, bins=100, color=COLORS[4], alpha=0.8, edgecolor='none')
ax.set_xlabel('Coalescence depth (steps to anchor)')
ax.set_ylabel('Count')
ax.set_title('Coalescence depth distribution')

# Anchor distribution (top 30)
ax = axes[1]
anchor_counts = Counter(df['coalescence_anchor'].values.tolist())
top30 = sorted(anchor_counts.items(), key=lambda x: -x[1])[:30]
anchors = [str(a) for a, _ in top30]
acounts = [c for _, c in top30]
ax.barh(range(len(top30)), acounts, color=COLORS[5], alpha=0.8)
ax.set_yticks(range(len(top30)))
ax.set_yticklabels(anchors, fontsize=9)
ax.set_xlabel('Count')
ax.set_title('Top 30 coalescence anchors')
ax.invert_yaxis()

plt.tight_layout()
fig.savefig(FIG_DIR / "anchor_distribution.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "anchor_distribution.png", dpi=150, bbox_inches='tight')
plt.close(fig)

print(f"  Top anchor: {top30[0][0]} with {top30[0][1]:,} members")
print(f"  Top 10 anchors cover {sum(c for _,c in top30[:10])/len(df)*100:.1f}% of data")

# ══════════════════════════════════════════════════
# 6. Split boundaries visualization
# ══════════════════════════════════════════════════
print("\n6. Split boundaries...", flush=True)

bl = df['bit_length'].values

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 6a. Bit-length distribution (full dataset)
ax = axes[0]
bl_counts = np.bincount(bl, minlength=25)[1:]
bls = np.arange(1, len(bl_counts) + 1)
ax.bar(bls, bl_counts, color=COLORS[0], alpha=0.8)
ax.set_xlabel('Bit-length')
ax.set_ylabel('Count')
ax.set_title('Numbers per bit-length')
ax.set_yscale('log')

# 6b. Bit-length holdout split
ax = axes[1]
bl_split = splits_data['bitlength']
for label, key, color in [('Train', 'train', COLORS[2]),
                           ('Test', 'test', COLORS[5])]:
    idx_arr = bl_split[key]
    bl_sub = bl[idx_arr]
    bl_sub_counts = np.bincount(bl_sub, minlength=25)[1:]
    ax.bar(bls, bl_sub_counts, alpha=0.6, color=color, label=label)
ax.axvline(20.5, color='red', linestyle='--', linewidth=2, label='Train/test boundary')
ax.set_xlabel('Bit-length')
ax.set_ylabel('Count')
ax.set_title('Bit-length holdout split')
ax.set_yscale('log')
ax.legend()

# 6c. Residue holdout split
ax = axes[2]
res_split = splits_data['residue']
residues_mod16 = df['mod_16'].values
for label, key, color in [('Train', 'train', COLORS[2]),
                           ('Test', 'test', COLORS[5])]:
    idx_arr = res_split[key]
    res_sub = residues_mod16[idx_arr]
    res_counts = np.bincount(res_sub, minlength=16)
    ax.bar(np.arange(16), res_counts, alpha=0.6, color=color, label=label)
ax.set_xlabel('Residue mod 16')
ax.set_ylabel('Count')
ax.set_title('Residue holdout split')
ax.set_xticks(range(16))
ax.legend()

plt.tight_layout()
fig.savefig(FIG_DIR / "split_boundaries.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "split_boundaries.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# ══════════════════════════════════════════════════
# 7. Stopping time vs bit-length (raw + residual)
# ══════════════════════════════════════════════════
print("\n7. Stopping time vs bit-length...", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Subsample for scatter
idx_sub = rng.choice(len(df), size=100_000, replace=False)

ax = axes[0]
ax.scatter(df['bit_length'].values[idx_sub], df['stopping_time'].values[idx_sub],
           s=0.5, alpha=0.1, color=COLORS[0])
ax.set_xlabel('Bit-length')
ax.set_ylabel('Stopping time')
ax.set_title('Raw stopping time vs bit-length')

ax = axes[1]
ax.scatter(df['bit_length'].values[idx_sub], df['stopping_time_residual'].values[idx_sub],
           s=0.5, alpha=0.1, color=COLORS[2])
ax.set_xlabel('Bit-length')
ax.set_ylabel('Stopping time residual')
ax.set_title('Residual stopping time vs bit-length')
ax.axhline(0, color='red', linestyle='--', alpha=0.5)

plt.tight_layout()
fig.savefig(FIG_DIR / "stopping_time_vs_bitlength.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "stopping_time_vs_bitlength.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# ══════════════════════════════════════════════════
# 8. OOD sample overview
# ══════════════════════════════════════════════════
print("\n8. OOD sample overview...", flush=True)

ood = pd.read_parquet("data/ood_sample/ood_samples.parquet")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Samples per bit-length
ax = axes[0]
ood_bl_counts = ood['bit_length'].value_counts().sort_index()
ax.bar(ood_bl_counts.index, ood_bl_counts.values, color=COLORS[0], alpha=0.8)
ax.set_xlabel('Bit-length')
ax.set_ylabel('Count')
ax.set_title(f'OOD samples per bit-length (n={len(ood):,})')

# Stopping time by bit-length
ax = axes[1]
for bl_val in sorted(ood['bit_length'].unique()):
    mask = ood['bit_length'] == bl_val
    st_vals = ood.loc[mask, 'stopping_time'].values
    ax.scatter([bl_val]*len(st_vals), st_vals, s=1, alpha=0.3, color=COLORS[1])
ax.set_xlabel('Bit-length')
ax.set_ylabel('Stopping time')
ax.set_title('OOD stopping time by bit-length')

# Family coverage comparison
ax = axes[2]
train_families = set(df['family_guarded'].unique())
ood_families = set(ood['coalescence_anchor'].unique())
overlap = len(train_families & ood_families)
train_only = len(train_families - ood_families)
ood_only = len(ood_families - train_families)
bars = ax.bar(['Shared', 'Train only', 'OOD only'],
              [overlap, train_only, ood_only],
              color=[COLORS[2], COLORS[0], COLORS[5]], alpha=0.8)
ax.set_ylabel('Number of families')
ax.set_title('Family overlap: train vs OOD')
for bar, val in zip(bars, [overlap, train_only, ood_only]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
            str(val), ha='center', fontsize=12)

plt.tight_layout()
fig.savefig(FIG_DIR / "ood_overview.pdf", bbox_inches='tight')
fig.savefig(FIG_DIR / "ood_overview.png", dpi=150, bbox_inches='tight')
plt.close(fig)

print(f"  OOD families shared with train: {overlap}")
print(f"  Train-only families: {train_only}")
print(f"  OOD-only families: {ood_only}")

# ══════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════
print("\n═══ EDA Complete ═══")
print(f"  8 figure groups saved to {FIG_DIR}/")
figs = list(FIG_DIR.glob("*.png"))
print(f"  Total files: {len(figs)} PNG + {len(list(FIG_DIR.glob('*.pdf')))} PDF")
