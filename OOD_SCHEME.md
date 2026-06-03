# Stratified OOD Sampling Scheme

## Design (locked before any model training)

- **Range:** bit-lengths 24 to 40 (~10^6.9 to ~10^12.0)
- **Samples per bit-length:** adaptive (5000 for BL 24-33, 1000 for BL 34-35, 500 for BL 36-37, 200 for BL 38-40)
- **Residue stratification:** mod 8
- **Seed:** 2026
- **Total samples:** 57,592

## Rationale

- Log-uniform over bit-length ensures representation across scales
- Residue stratification prevents arithmetic bias
- Fixed seed + fixed count = fully reproducible, no cherry-picking
- Adaptive counts for large BL due to computational cost of big-integer orbits
- Scheme designed and locked before any model is trained
