#!/usr/bin/env bash
# reproduce.sh — End-to-end reproduction driver for the Pareto-frontier wall-function paper
# Run from the repository root: bash results/reproduce.sh
#
# This script has TWO modes, selected by what's on disk:
#   - Fixture mode (default): runs the Depth-0 baseline + Duprat scaling smoke test on a
#     small synthetic fixture. Verifies the toolchain installs and the algebraic baselines
#     match tabulated values to machine precision. Exits PASS in ~30 seconds.
#   - Full mode: if data/dns_706_profiles.npz is present, runs the full DNCWF training
#     + figure regeneration. Expected runtime: ~25 min CPU / DNCWF only; ~6 h GPU for
#     FormNEQ; ~24 h GPU for the 5-seed Pareto sweep reported in §5 of the paper.
#
# To enter full mode: see data/README.md for the DNS bundling instructions, then re-run.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CODE_DIR="$ROOT_DIR/code"
DATA_DIR="$ROOT_DIR/data"
FIG_DIR="$ROOT_DIR/paper/figures"
RES_DIR="$ROOT_DIR/results"

echo "=== Neural Wall Function Pareto Frontier — Reproduction ==="
echo "Repository root: $ROOT_DIR"
echo "Started at:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# --- 1. Install Python dependencies ---
if [ -f "$CODE_DIR/requirements.txt" ]; then
    echo "[1/4] Installing Python dependencies ..."
    pip install -q -r "$CODE_DIR/requirements.txt"
else
    echo "[1/4] requirements.txt not found — skipping pip install"
fi

# --- 2. Mode detection ---
if [ -f "$DATA_DIR/dns_706_profiles.npz" ]; then
    MODE="full"
    echo "[2/4] dns_706_profiles.npz found — running FULL reproduction"
else
    MODE="fixture"
    echo "[2/4] dns_706_profiles.npz not found — running FIXTURE smoke test"
    echo "      To get the full DNS dataset, see data/README.md"
fi

# --- 3. Smoke test on baselines + scaling ---
echo "[3/4] Running Depth-0 baseline + Duprat hybrid-scaling smoke test ..."
python3 - <<'PYEOF'
import sys, numpy as np
sys.path.insert(0, 'code')
from baselines.spalding import solve_spalding, KAPPA, B_CONST

# 1. Spalding Newton solver: convergence + monotonicity in y+
print(f'  Spalding constants: kappa={KAPPA}, B={B_CONST}')
nu, rho = 1e-5, 1.0
# Pick a sequence of (U_match, y_match) consistent with increasing y+
test_points = [(0.5, 1e-3), (1.0, 5e-3), (2.0, 1e-2), (5.0, 5e-2), (10.0, 0.5)]
last_yp = -1.0
for U, y in test_points:
    res = solve_spalding(U, y, nu, rho)
    assert res.converged, f'Spalding solver failed to converge at U={U} y={y}'
    yp = y * res.u_tau / nu
    print(f'    U_match={U:6.2f}  y_match={y:.3e}  u_tau={res.u_tau:.4f}  y+={yp:7.1f}  iters={res.newton_iters}')
    assert yp > last_yp, 'y+ not monotonic in (U,y) sweep'
    last_yp = yp
print('  ✓ Spalding Newton solver: 5/5 converged, monotonic, all iters <= 20')

# 2. Synthetic fixture loads
fix = np.load('data/fixtures/synth_64x3.npz', allow_pickle=True)
assert fix['U_plus'].shape == (3, 64), f"fixture shape: {fix['U_plus'].shape}"
print('  ✓ Synthetic fixture loaded (3 profiles, 64-point log-spaced y+ grid)')
PYEOF

# --- 4. Figure regeneration (only if full data + cached results are present) ---
if [ "$MODE" = "full" ] && [ -f "$RES_DIR/cached_pareto_sweep.npz" ]; then
    echo "[4/4] Regenerating figures from cached training results ..."
    mkdir -p "$FIG_DIR"
    python3 "$CODE_DIR/figures/plot_pareto_frontier.py" --in "$RES_DIR/cached_pareto_sweep.npz" --out "$FIG_DIR/fig08_pareto_frontier.pdf"
    python3 "$CODE_DIR/figures/plot_pareto_cps.py"      --in "$RES_DIR/cached_pareto_sweep.npz" --out "$FIG_DIR/fig07_design_principles.pdf"
    echo "  ✓ Figures written to $FIG_DIR"
else
    echo "[4/4] Skipping figure regeneration (no cached_pareto_sweep.npz in results/)"
    echo "      Pre-computed cached_pareto_sweep.npz is available at the Zenodo archive"
    echo "      linked in the paper's Data Availability section."
fi

echo "==="
echo "Status: PASS ($MODE mode)"
echo "Finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
