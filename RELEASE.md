# Release artifact — contents and regeneration

This folder is the code release for the paper *"When Representations Beat
Features: A Behavioral-Family Benchmark on Collatz Dynamics."* It contains all
source code plus the result files that back every number in the paper. No data is
shipped: every dataset artifact is a deterministic output of the code and rebuilds
from the seeds pinned in `DATA_MANIFEST.md`.

## What is included

- **All source code** (`*.py`, top level) — orbit generation, feature
  computation, family labeling, split creation, model training/eval, ablations,
  and analysis scripts. Plus `requirements.txt`.
- **`results/`** (5.6 MB) — the 41 JSON/parquet/npz result files that every
  table and figure in the paper traces back to. (The ~199 MB of per-sample
  prediction dumps, `results/xgboost/model_*.json`, are **omitted**; they are
  regenerable and are not needed to verify any reported number.)
- **`OOD_SCHEME.md`** — the pre-registered OOD sampling scheme, locked before any
  model training. This is the one artifact not produced by code; it documents how
  the large-OOD evaluation set was specified in advance.
- **`README.md`**, **`DATA_MANIFEST.md`** — project overview, reproduction
  instructions, and pinned data hashes/seeds.

## Regenerating the data

Nothing under `data/` is shipped; it all rebuilds deterministically (seeds
42 / 2026) and reproduces the byte-for-byte hashes recorded in
`DATA_MANIFEST.md`. Run the pipeline in the order documented in `README.md`:

| Artifact | Size | Built by |
|---|---|---|
| `data/orbits/` (raw odd-only orbits) | 1.2 GB | `python generate_orbits.py` |
| `data/features*.parquet` (engineered features) | ~493 MB | `python compute_features.py` |
| family labels + guardrails | — | `assign_family_labels.py`, `apply_family_guardrails.py` |
| anchor vocabulary, residual targets | — | `compute_anchor_vocabulary.py`, `compute_residual_targets.py` |
| `data/splits/` (random / bit-length / residue) | ~41 MB | `python create_splits.py` |
| `data/ood_sample/` (large-OOD eval set) | ~2 MB | `python design_ood_sample.py` (per `OOD_SCHEME.md`) |
| model checkpoints (transformer / LSTM) | ~81 MB | `train_transformer.py`, `train_lstm.py` |
| `results/xgboost/model_*.json` (prediction dumps) | ~199 MB | rerun the relevant `train_*` / `eval_*` script |

Pipeline order: generate → features → labels → guardrails → residual targets →
splits → train → eval.

