#!/usr/bin/env python3
"""Generate the odd-only orbit trajectory figure for a large starting value (paper Sec III.A).
Plots log2(orbit value) vs odd-only step for n=8400511 (24-bit), showing the
characteristic rise-and-fall before convergence. Verified: 256 odd-only steps, peak ~2^35.6.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

def step(x):
    y = 3 * x + 1
    while y % 2 == 0:
        y //= 2
    return y

def oddpart(n):
    while n % 2 == 0:
        n //= 2
    return n

def full_orbit(n):
    x = oddpart(n); s = [x]
    while x != 1:
        x = step(x); s.append(x)
    return s

N = 8400511
seq = full_orbit(N)
assert seq[-1] == 1
log2vals = [float(np.log2(v)) for v in seq]
steps = list(range(len(seq)))
peak_idx = int(np.argmax(log2vals))

plt.rcParams.update({'font.size': 12, 'axes.labelsize': 14,
                     'xtick.labelsize': 12, 'ytick.labelsize': 12, 'figure.dpi': 150})
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(steps, log2vals, '-', color='#4C72B0', linewidth=1.2)
ax.axhline(y=float(np.log2(N)), color='gray', linestyle=':', alpha=0.7,
           label=f'start ($\\log_2 n$={np.log2(N):.1f})')
ax.plot(peak_idx, log2vals[peak_idx], 'o', color='#C44E52', markersize=5,
        label=f'peak ($\\approx 2^{{{log2vals[peak_idx]:.1f}}}$)')
ax.set_xlabel('Odd-only step $t$')
ax.set_ylabel('$\\log_2(x_t)$')
ax.set_title(f'Odd-only orbit of $n={N:,}$ ({len(seq)-1} steps)')
ax.legend(fontsize=10, loc='upper right')
ax.set_ylim(bottom=0)
plt.tight_layout()

outdir = Path('figures/orbit_example')
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / 'orbit_8400511.pdf', bbox_inches='tight')
fig.savefig(outdir / 'orbit_8400511.png', bbox_inches='tight')
print(f"saved figure: n={N}, steps={len(seq)-1}, peak=2^{log2vals[peak_idx]:.2f} at step {peak_idx}")

# Save raw data alongside the figure for independent verification (per project rules)
import json
json.dump({'n': N, 'n_steps': len(seq) - 1, 'peak_value': max(seq),
           'peak_log2': log2vals[peak_idx], 'orbit_log2': log2vals},
          open(outdir / 'orbit_8400511_data.json', 'w'))
print("saved raw data json")
