# H1 cross-analysis (novel-orbit x anchor-visibility) — AUTHORITATIVE

Full BL-holdout test n=7,340,032; all-Family=0.7247 matches paper table 0.725.
pct_novel=0.7969  pct_anchor_visible=0.5445

| cell | n | ST | MA | Family |
|---|---|---|---|---|
| shared_visible | 1,068,678 | 0.4195 | 0.1307 | 0.9709 |
| novel_visible | 2,928,201 | 0.7541 | 0.528 | 0.9689 |
| shared_hidden | 421,896 | 0.2522 | 0.1356 | 0.7464 |
| novel_hidden | 2,921,257 | 0.256 | 0.5079 | 0.5362 |
| all | 7,340,032 | 0.519 | 0.5323 | 0.7247 |
| XGBoost BL OOD | - | 0.056 | 0.216 | 0.011 |

FAMILY anchor-visibility effect: within novel +0.433, within shared +0.225
FAMILY orbit-novelty effect: within visible +0.002, within hidden +0.210
Doubly-clean (novel+hidden) Family = 0.5362 (~49x XGBoost)

Note: for ST/MA residuals anchor-visibility barely matters (anchor token = family label, not a residual cue);
MA on shared orbits is low (0.16-0.19) due to the prefix->multiple-residual-label noise already noted in the paper.
