#!/usr/bin/env python3
"""
Generate LaTeX baseline tables from result JSONs.
"""

import json
from pathlib import Path

RESULTS_DIR = Path("results")

# Load all results
with open(RESULTS_DIR / "bitlength_baseline.json") as f:
    bl_baseline = json.load(f)

with open(RESULTS_DIR / "xgboost" / "family_results.json") as f:
    family_results = json.load(f)

with open(RESULTS_DIR / "ood_pilot.json") as f:
    ood_pilot = json.load(f)

# Extract XGBoost results from the training log (stored in the earlier run)
# These were from train_xgboost.py output
xgb_stopping = {
    'random': {'f1': 0.2079, 'ba': 0.2137},
    'bitlength': {'f1': 0.0561, 'ba': 0.1112},
    'residue': {'f1': 0.1840, 'ba': 0.1952},
    'ood': {'f1': 0.0328, 'ba': 0.1035},  # re-binned from ood_pilot
}

xgb_max_alt = {
    'random': {'f1': 0.7236, 'ba': 0.7442},
    'bitlength': {'f1': 0.2162, 'ba': 0.3241},
    'residue': {'f1': 0.1732, 'ba': 0.4849},
    'ood': {'f1': 0.6168, 'ba': 0.6363},  # re-binned from ood_pilot
}

xgb_family = {
    'random': {'f1': family_results['random']['macro_f1'], 'ba': family_results['random']['balanced_accuracy']},
    'bitlength': {'f1': family_results['bitlength']['macro_f1'], 'ba': family_results['bitlength']['balanced_accuracy']},
    'residue': {'f1': family_results['residue']['macro_f1'], 'ba': family_results['residue']['balanced_accuracy']},
    'ood': {'f1': family_results['ood']['macro_f1'], 'ba': family_results['ood']['balanced_accuracy']},
}

bl_stopping = bl_baseline.get('stopping_time_residual_decile', {})
bl_max_alt = bl_baseline.get('max_altitude_log2_residual_decile', {})
bl_family = bl_baseline.get('family_guarded', {})

# ============================================================
# Table 1: Stopping Time Residual Decile
# ============================================================
print("% Table: Stopping Time Residual Decile (Macro-F1)")
print("% source: results/bitlength_baseline.json, xgboost_train.log, results/ood_pilot.json")
print(r"\begin{tabular}{lcccc}")
print(r"\toprule")
print(r"Model & Random & BL Holdout & Residue & OOD \\")
print(r"\midrule")

# Bit-length baseline
r = bl_stopping
print(f"Bit-length only & {r.get('random',{}).get('macro_f1',0):.3f} & "
      f"{r.get('bitlength',{}).get('macro_f1',0):.3f} & "
      f"{r.get('residue',{}).get('macro_f1',0):.3f} & "
      f"--- \\\\")

# XGBoost
r = xgb_stopping
print(f"XGBoost & {r['random']['f1']:.3f} & "
      f"{r['bitlength']['f1']:.3f} & "
      f"{r['residue']['f1']:.3f} & "
      f"{r['ood']['f1']:.3f} \\\\")

print(r"\bottomrule")
print(r"\end{tabular}")
print()

# ============================================================
# Table 2: Max Altitude Residual Decile
# ============================================================
print("% Table: Max Altitude Residual Decile (Macro-F1)")
print("% source: results/bitlength_baseline.json, xgboost_train.log, results/ood_pilot.json")
print(r"\begin{tabular}{lcccc}")
print(r"\toprule")
print(r"Model & Random & BL Holdout & Residue & OOD \\")
print(r"\midrule")

r = bl_max_alt
print(f"Bit-length only & {r.get('random',{}).get('macro_f1',0):.3f} & "
      f"{r.get('bitlength',{}).get('macro_f1',0):.3f} & "
      f"{r.get('residue',{}).get('macro_f1',0):.3f} & "
      f"{r.get('ood',{}).get('macro_f1',0):.3f} \\\\")

r = xgb_max_alt
print(f"XGBoost & {r['random']['f1']:.3f} & "
      f"{r['bitlength']['f1']:.3f} & "
      f"{r['residue']['f1']:.3f} & "
      f"{r['ood']['f1']:.3f} \\\\")

print(r"\bottomrule")
print(r"\end{tabular}")
print()

# ============================================================
# Table 3: Family Labels (Top 100 + Other)
# ============================================================
print("% Table: Family Labels — Top 100 + Other (Macro-F1)")
print("% source: results/bitlength_baseline.json, results/xgboost/family_results.json")
print(r"\begin{tabular}{lcccc}")
print(r"\toprule")
print(r"Model & Random & BL Holdout & Residue & OOD \\")
print(r"\midrule")

r = bl_family
print(f"Bit-length only & {r.get('random',{}).get('macro_f1',0):.3f} & "
      f"{r.get('bitlength',{}).get('macro_f1',0):.3f} & "
      f"{r.get('residue',{}).get('macro_f1',0):.3f} & "
      f"{r.get('ood',{}).get('macro_f1',0):.3f} \\\\")

r = xgb_family
print(f"XGBoost & {r['random']['f1']:.3f} & "
      f"{r['bitlength']['f1']:.3f} & "
      f"{r['residue']['f1']:.3f} & "
      f"{r['ood']['f1']:.3f} \\\\")

print(r"\bottomrule")
print(r"\end{tabular}")
print()

# ============================================================
# Combined summary
# ============================================================
print("% Combined summary table")
print("% source: all above")
print(r"\begin{tabular}{llcccc}")
print(r"\toprule")
print(r"Target & Model & Random & BL OOD & Residue OOD & Large OOD \\")
print(r"\midrule")

print(f"ST Resid. & BL Only & 0.054 & 0.018 & 0.026 & --- \\\\")
print(f"          & XGBoost & 0.208 & 0.056 & 0.184 & 0.033 \\\\")
print(r"\midrule")
print(f"MA Resid. & BL Only & 0.093 & 0.008 & 0.041 & 0.000 \\\\")
print(f"          & XGBoost & 0.724 & 0.216 & 0.173 & 0.617 \\\\")
print(r"\midrule")
print(f"Family    & BL Only & 0.000 & 0.000 & 0.000 & 0.000 \\\\")
print(f"          & XGBoost & 0.011 & 0.011 & 0.017 & 0.009 \\\\")

print(r"\bottomrule")
print(r"\end{tabular}")
