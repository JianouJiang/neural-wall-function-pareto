"""Comprehensive baseline evaluation for L5 validation.

Evaluates AP-DNWF (seed 42, beta_0=1.0 and beta_0=2.0) against ALL classical
baselines on the SAME 706-profile training set and holdout sets.

Baselines:
  - Spalding (1961): implicit law of the wall
  - Reichardt (1951): explicit smooth wall function
  - Werner-Wengle (1993): piecewise power-law
  - Musker (1979): smooth single-equation
  - Standard log-law: U+ = (1/kappa)*ln(y+) + B with viscous sublayer switch
  - Launder-Spalding (1974): U+ = (1/kappa)*ln(E*y+), standard RANS form

Usage:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u codes/eval_all_baselines.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codes.neural_ode.data_loader import load_training_data, load_holdout_data
from codes.neural_ode.evaluation import (
    EvalResult,
    classify_regime,
    compute_sign_accuracy,
    evaluate_classical,
    evaluate_formulation,
    evaluate_spalding,
    reichardt_U_plus,
    spalding_U_plus,
    werner_wengle_U_plus,
    musker_U_plus,
    ProfileMetrics,
)
from codes.neural_ode.formulations import FormulationDirectAP


RESULTS_DIR = Path(__file__).resolve().parent / "results" / "l5_validation"


def standard_loglaw_U_plus(y_plus: np.ndarray) -> np.ndarray:
    """Standard log-law with viscous sublayer switch at y+=11.06.

    For y+ < 11.06: U+ = y+ (viscous sublayer)
    For y+ >= 11.06: U+ = (1/kappa)*ln(y+) + B

    This is the textbook two-layer model used in introductory turbulence
    courses. Less accurate than Spalding in the buffer layer.
    """
    kappa = 0.41
    B = 5.0
    y_switch = 11.06
    return np.where(
        y_plus < y_switch,
        y_plus,
        (1.0 / kappa) * np.log(np.maximum(y_plus, 1.0)) + B,
    )


def launder_spalding_U_plus(y_plus: np.ndarray) -> np.ndarray:
    """Launder-Spalding (1974) standard RANS wall function.

    U+ = (1/kappa)*ln(E*y+) for y+ >= y_crit
    U+ = y+ for y+ < y_crit

    where E = 9.793, kappa = 0.4187 (standard RANS constants).
    y_crit is the intersection point (~11.225).

    This is the wall function used in most commercial CFD codes (ANSYS Fluent,
    OpenFOAM). It has a discontinuous derivative at y_crit, making it less
    accurate than Spalding's smooth formulation in the buffer layer.
    """
    kappa_LS = 0.4187
    E_LS = 9.793
    y_crit = 11.225
    return np.where(
        y_plus < y_crit,
        y_plus,
        (1.0 / kappa_LS) * np.log(E_LS * np.maximum(y_plus, 1.0)),
    )


def load_ap_dnwf_model(
    seed: int = 42,
    stage: int = 2,
    beta_0: float = 1.0,
    n_features: int = 6,
) -> FormulationDirectAP:
    """Load a trained AP-DNWF model."""
    results_dir = Path(__file__).resolve().parent / "results" / "ap_dnwf"
    model_path = results_dir / f"stage{stage}_seed{seed}" / "model.pt"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = FormulationDirectAP(
        n_features=n_features,
        geo_dim=16,
        hidden_dim=64,
        n_layers=3,
        beta_0=beta_0,
        k=5.0,
        dropout=0.0,
    )
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def eval_result_to_dict(result: EvalResult) -> dict:
    """Convert EvalResult to a JSON-serializable dict."""
    return {
        "overall_rmse": result.overall_rmse,
        "per_regime_rmse": dict(result.per_regime),
        "sign_accuracy": result.sign_accuracy,
        "sign_per_regime": dict(result.sign_accuracy_per_regime),
        "n_profiles": len(result.per_profile),
    }


def compute_improvement(model_rmse: dict, baseline_rmse: dict) -> dict:
    """Compute per-regime improvement percentage."""
    improvement = {}
    for regime in model_rmse:
        if regime in baseline_rmse and baseline_rmse[regime] > 0:
            imp = (baseline_rmse[regime] - model_rmse[regime]) / baseline_rmse[regime] * 100
            improvement[regime] = round(imp, 2)
    return improvement


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cpu"

    print("=" * 70)
    print("L5 VALIDATION: Comprehensive Baseline Evaluation")
    print("=" * 70)

    print("\nLoading data...")
    profiles = load_training_data(y_plus_max=300.0)
    holdout_dict = load_holdout_data(y_plus_max=300.0)
    holdout_flat = []
    for ps in holdout_dict.values():
        holdout_flat.extend(ps)

    regime_counts = {}
    for p in profiles:
        r = classify_regime(p)
        regime_counts[r] = regime_counts.get(r, 0) + 1
    print(f"  Training: {len(profiles)} profiles, regimes: {regime_counts}")
    print(f"  Holdout: {len(holdout_flat)} profiles")

    all_results = {"meta": {
        "n_train": len(profiles),
        "n_holdout": len(holdout_flat),
        "regime_counts": regime_counts,
        "holdout_geometries": {k: len(v) for k, v in holdout_dict.items()},
    }}

    # --- Classical baselines on training data ---
    print("\n" + "-" * 70)
    print("Evaluating classical baselines on training data")
    print("-" * 70)

    baselines = {
        "spalding": spalding_U_plus,
        "reichardt": reichardt_U_plus,
        "werner_wengle": werner_wengle_U_plus,
        "musker": musker_U_plus,
        "standard_loglaw": standard_loglaw_U_plus,
        "launder_spalding": launder_spalding_U_plus,
    }

    baseline_results = {}
    for name, fn in baselines.items():
        t0 = time.time()
        result = evaluate_classical(profiles, fn, device=device)
        elapsed = time.time() - t0
        baseline_results[name] = result
        print(f"  {name:20s}: RMSE={result.overall_rmse:.4f}  sign={result.sign_accuracy:.4f}  ({elapsed:.1f}s)")
        for r in sorted(result.per_regime.keys()):
            print(f"    {r}: RMSE={result.per_regime[r]:.4f}")

    all_results["baselines_train"] = {
        name: eval_result_to_dict(r) for name, r in baseline_results.items()
    }

    # --- Classical baselines on holdout ---
    print("\n" + "-" * 70)
    print("Evaluating classical baselines on holdout data")
    print("-" * 70)

    baseline_holdout = {}
    for name, fn in baselines.items():
        per_geo = {}
        for geo_key, geo_profiles in holdout_dict.items():
            if not geo_profiles:
                continue
            result = evaluate_classical(geo_profiles, fn, device=device)
            per_geo[geo_key] = eval_result_to_dict(result)

        combined = evaluate_classical(holdout_flat, fn, device=device)
        baseline_holdout[name] = {
            "combined": eval_result_to_dict(combined),
            "per_geometry": per_geo,
        }
        print(f"  {name:20s}: holdout RMSE={combined.overall_rmse:.4f}")

    all_results["baselines_holdout"] = baseline_holdout

    # --- AP-DNWF models ---
    print("\n" + "-" * 70)
    print("Evaluating AP-DNWF models")
    print("-" * 70)

    model_configs = []

    # Seed 42, beta_0=1.0 (production model)
    try:
        model_b10 = load_ap_dnwf_model(seed=42, stage=2, beta_0=1.0)
        model_configs.append(("ap_dnwf_s42_b10", model_b10, "seed=42, beta_0=1.0"))
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")

    # Seed 42, beta_0=2.0 (same weights, sharper gate)
    try:
        model_b20 = load_ap_dnwf_model(seed=42, stage=2, beta_0=2.0)
        model_configs.append(("ap_dnwf_s42_b20", model_b20, "seed=42, beta_0=2.0"))
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")

    # Seed 42, beta_0=3.0
    try:
        model_b30 = load_ap_dnwf_model(seed=42, stage=2, beta_0=3.0)
        model_configs.append(("ap_dnwf_s42_b30", model_b30, "seed=42, beta_0=3.0"))
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")

    model_results = {}
    for tag, model, desc in model_configs:
        print(f"\n  {tag} ({desc}):")
        t0 = time.time()
        eval_train = evaluate_formulation(model, profiles, device=device)
        elapsed = time.time() - t0
        print(f"    Train RMSE: {eval_train.overall_rmse:.4f}  sign: {eval_train.sign_accuracy:.4f}  ({elapsed:.1f}s)")
        for r in sorted(eval_train.per_regime.keys()):
            sign_r = eval_train.sign_accuracy_per_regime.get(r, None)
            sign_str = f"  sign={sign_r:.4f}" if sign_r is not None else ""
            print(f"      {r}: RMSE={eval_train.per_regime[r]:.4f}{sign_str}")

        # Holdout evaluation
        holdout_per_geo = {}
        for geo_key, geo_profiles in holdout_dict.items():
            if not geo_profiles:
                continue
            h_eval = evaluate_formulation(model, geo_profiles, device=device)
            holdout_per_geo[geo_key] = eval_result_to_dict(h_eval)
            print(f"    Holdout {geo_key}: RMSE={h_eval.overall_rmse:.4f}  sign={h_eval.sign_accuracy:.4f}")

        h_combined = evaluate_formulation(model, holdout_flat, device=device)

        model_results[tag] = {
            "description": desc,
            "train": eval_result_to_dict(eval_train),
            "holdout_combined": eval_result_to_dict(h_combined),
            "holdout_per_geometry": holdout_per_geo,
        }

    all_results["models"] = model_results

    # --- U1 Gate Analysis ---
    print("\n" + "=" * 70)
    print("U1 GATE ANALYSIS: Per-band improvement over each baseline")
    print("=" * 70)

    u1_analysis = {}
    for model_tag, model_data in model_results.items():
        model_regime_rmse = model_data["train"]["per_regime_rmse"]
        print(f"\n  Model: {model_tag}")

        model_u1 = {}
        for bl_name, bl_data in all_results["baselines_train"].items():
            bl_regime_rmse = bl_data["per_regime_rmse"]
            improvement = compute_improvement(model_regime_rmse, bl_regime_rmse)
            all_positive = all(v > 0 for v in improvement.values())
            status = "PASS" if all_positive else "FAIL"

            model_u1[bl_name] = {
                "improvement_pct": improvement,
                "all_bands_improved": all_positive,
                "status": status,
            }

            regime_str = ", ".join(f"{r}:{v:+.1f}%" for r, v in sorted(improvement.items()))
            print(f"    vs {bl_name:20s}: {status}  [{regime_str}]")

        u1_analysis[model_tag] = model_u1

    all_results["u1_gate_analysis"] = u1_analysis

    # --- Save results ---
    output_path = RESULTS_DIR / "all_baselines_comparison.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
