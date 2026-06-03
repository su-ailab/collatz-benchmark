# When Representations Beat Features: A Behavioral-Family Benchmark on Collatz Dynamics

Code release for the ICDM 2026 Applied Track paper. The benchmark frames odd-only
Collatz dynamics as a representation-learning problem: predict predeclared
behavioral families and detrended trajectory targets from orbit prefixes, under a
pre-registered out-of-distribution (OOD) protocol.

**Disclaimer:** This work concerns *representation learning on Collatz dynamics*,
not the conjecture itself. We make no claim about convergence, divergence, or
progress toward proving or disproving the Collatz conjecture.

## Key Findings

- Both sequence models recover 101-class behavioral families at high accuracy
  (Macro-F1 up to 0.77), a task on which 13 hand-crafted arithmetic features
  perform at chance (F1 = 0.01).
- The gain comes from the orbit-prefix input representation, not the architecture:
  an LSTM and a transformer reach it alike.
- Under a bit-length holdout (train on numbers below the test range), family
  prediction degrades but stays many times above the feature baseline, including
  under a stacked control that hides the coalescence anchor.
- The detrended trajectory targets (residual stopping time, max altitude) do not
  generalize across scale for any model, isolating coalescence families as the
  component that transfers.
- A prefix-length ablation reveals a phase transition: family information emerges
  only after roughly twenty orbit steps.

## Requirements

- Python 3.10+
- PyTorch, XGBoost, scikit-learn, SHAP
- pandas, numpy, pyarrow, matplotlib, seaborn

```bash
pip install -r requirements.txt
```

## Reproduction

No data is shipped; everything rebuilds deterministically (seeds 42 / 2026) and
reproduces the hashes pinned in `DATA_MANIFEST.md`. Run the steps in order;
step 1 below builds `data/` from scratch, and later scripts read from and write
to `data/` and `results/`.

### 1. Build the dataset

```bash
python3 generate_orbits.py              # odd-only Collatz orbits (parallelized)
python3 compute_anchor_vocabulary.py    # predeclared anchor set (n = 1..10^4)
python3 compute_features.py             # arithmetic features + orbit prefixes
python3 assign_family_labels.py         # family labels via coalescence anchor
python3 apply_family_guardrails.py      # merge rare families, check dominance
python3 family_redundancy_test.py       # families != stopping time in disguise
python3 family_stability_test.py        # labels persist across subsamples / scale
python3 compute_residual_targets.py     # bit-length-detrended targets
python3 create_splits.py                # random / bit-length / residue splits
python3 design_ood_sample.py            # pre-registered large-OOD set (see OOD_SCHEME.md)
```

### 2. Tabular baselines

```bash
python3 bitlength_baseline.py
python3 train_xgboost.py                 # residual targets
python3 train_xgboost_family.py          # family classification
python3 run_shap.py
python3 ood_pilot.py
```

### 3. Sequence models

```bash
python3 train_transformer.py             # stratified ~1-2M subset, not full 10^7
python3 train_lstm.py
python3 prefix_ablation.py               # L = {5, 10, 20, 40}
python3 eval_transformer_splits.py
python3 retrain_ood_proper.py            # per-split retrain on the train band only
```

### 4. Interpretation and analysis

```bash
python3 linear_probes.py
python3 nearest_neighbors.py
python3 embedding_plots.py
python3 seed_variance_ood.py             # multi-seed OOD ranges
python3 bootstrap_cis.py                 # bootstrap confidence intervals
```

## Key design decisions

- **Odd-only map:** compresses even steps, shortening orbit prefixes ~3x.
- **Predeclared anchor set:** all odd numbers below 10,000 from orbits of
  n = 1..10^4. Labels are intrinsic to each orbit, so there is no train/test
  leakage in the labels.
- **Residual targets:** actual minus expected-for-bit-length, removing the
  trivial scale confound.
- **Bit-length holdout:** train below a bit-length, test above it, forcing genuine
  scale generalization. Deep models are retrained per split on the train band only
  (`retrain_ood_proper.py`) so OOD numbers are leakage-free.
- **Pre-registered OOD sampling:** log-uniform over bit-length with a fixed seed,
  locked before training (`OOD_SCHEME.md`), preventing post-hoc cherry-picking.

## Results

Every number in the paper traces to a file under `results/`:
`results/xgboost/` (tabular models, SHAP), `results/transformer/` and
`results/lstm/` (training, ablations, probes, embeddings), `results/family_*.json`
(family validation), `results/ood_*` and `results/*_ood*` (OOD evaluations), and
the loose JSON files for seed variance, bootstrap CIs, and the 5x+1 feasibility
probe.

## License

Released under the MIT License. See `LICENSE`.
