# Data & Model Integrity Manifest
#
# Frozen fingerprint of the artifacts the paper's results are computed from.
# A future session can run:  md5sum -c DATA_MANIFEST.md5  (after stripping comments)
# to confirm it is looking at the SAME data/checkpoints this paper was built on.
# Generated: 2026-05-30
#
# Generation determinism (verified 2026-05-30):
#   - orbits/features/anchors/residuals: NO randomness (pure functions)
#   - splits  (create_splits.py):  fixed SEED=42
#   - OOD sample (design_ood_sample.py): fixed SEED=2026
#   - model TRAINING is NOT seeded (GPU non-determinism) -> checkpoints are
#     committed to git so evaluation numbers are reproducible against them.
#
## data/ (gitignored - regenerate via scripts; hashes pin the exact bytes used)
1b03d115932193866327311cc0835f6f  data/features.parquet
bbfab75f45238129256b326204566dfa  data/features_guarded.parquet
6f8c4fb5fc9f5776a36ce3c3b39226b1  data/features_final.parquet
3280ea06488c7799f77284525b98c7c0  data/anchor_vocabulary.json
21f791abf048ec96a9c9fb1de00432ed  data/tokenizer_config.json
90a639655cbd8ffdf44b87d88eb29077  data/splits/random.npz
a1d6eeda4efaa13b54a8948fbb58fc9f  data/splits/bitlength.npz
54b5abadea3f78fefed9d54055d9c4ab  data/splits/residue.npz
a8dd437829b1d780a7b29c7cc28b21dc  data/ood_sample/ood_samples.parquet

## checkpoints/ (committed to git)
e17a3b30a429019d66bbf059b7b3ee9a  checkpoints/transformer/best_model.pt
161f7c632b23b882872872a521c305ad  checkpoints/transformer/final_model.pt
418b43da63bbd0e22ddcd06f4e7dab44  checkpoints/lstm/epoch_30.pt

## results/ JSONs the paper cites (committed to git)
10ce1f1c95eebb12b4a6165d9f6015c6  results/transformer/all_splits_results.json
32ed85586e0817e6306a3d308c3dfeb3  results/lstm/all_splits_results.json
c5230df67bcb6378ef41095214c194da  results/xgboost/family_results.json
cf9698a3033120ef291886187ae3ce82  results/ood_pilot.json
7f60fb5700d41c866cc469ff8049e797  results/bitlength_baseline.json
92b0109749c35d6b724010239bbe2855  results/transformer/prefix_ablation.json
c7a0642fc76f9469abadc6c94b802023  results/transformer/L40_full_results.json
2d830807f7870fbf0d82662ab39bfbb8  results/transformer/linear_probes.json
c523cc52d8880fccce55ad9a133562fc  results/transformer/orbit_sharing_analysis.json
7c9bee7d752f9faa0099bdca96a6c648  results/transformer/anchor_visibility_bootstrap.json
9e3ba7963b1f8f5c71365564be58cc50  results/residual_targets.json
c1a7a3322640244b02c6f7ee312f1834  results/residual_motivation_check.json
