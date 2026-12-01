# Robust Deep Low Rank Model (RDLM) — Projected Subgradient Experiments

Numerical experiments accompanying our paper on the Normalized Projected Subgradient Algorithm (PSGA) for Robust Deep Matrix Factorization.

## Installation

Python 3.9+ is recommended. Install the dependencies with:

```bash
pip install -r requirements.txt

## Repository Structure

- `01_scalar_landscape/` — 2D contour and 3D surface plots of the scalar RDLM objective.
- `02_synthetic/` — Exact-rank nonnegative RDNMF comparing `Pol`, `Log`, `Log-Lin`, and `Geo` step sizes, including permutation-orbit distance diagnostics.
- `03_cbcl_faces/` — MIT CBCL 19x19 face recovery with 10% salt-and-pepper corruption comparing PSGA against cyclic weighted-median L1 coordinate descent (independent Python implementation of the Gillis–Vavasis / Daglayan et al. 2024 component updates) under a 75-second optimization-time budget.

## Running the Experiments

Run each experiment from inside its own folder:

```bash
# 1. Scalar landscape figures
cd 01_scalar_landscape
python rdlm_landscape.py

# 2. Synthetic nonnegative RDNMF experiment
cd ../02_synthetic
python main.py --max-iter 10000 --plot-iter 2000

# 3. MIT CBCL faces (place .pgm files in 03_cbcl_faces/data/face/ first)
cd ../03_cbcl_faces
python compare_gillis.py
```

Note: Wall-clock checkpoint results (25 s, 50 s, 75 s) in `03_cbcl_faces` depend slightly on CPU and BLAS configuration.
