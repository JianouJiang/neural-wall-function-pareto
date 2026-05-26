"""Diagnostic barrier metrics for the three-barrier framework.

Computes three quantitative metrics characterizing structural barriers
in neural wall functions:

  B1 (Monotonicity): sign-accuracy deficit on reversed-flow profiles
  B2 (Regime leakage): fraction of equilibrium profiles contaminated by gate
  B3 (Re_tau cliff): severity of generalization degradation across Re_tau bands
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor


def compute_monotonicity_barrier(
    sign_accuracy_R5: float,
    n_R5_reversed: int,
    n_R5_total: int,
) -> dict:
    """Barrier 1: Monotonicity barrier metric.

    M_B1 = 1 - (R5 sign accuracy) for closures with nu_t >= 0.
    For formulations that can predict reversed flow, M_B1 < 1.

    Returns dict with metric value and supporting statistics.
    """
    m_b1 = 1.0 - sign_accuracy_R5
    return {
        "M_B1": m_b1,
        "sign_accuracy_R5": sign_accuracy_R5,
        "n_R5_reversed": n_R5_reversed,
        "n_R5_total": n_R5_total,
        "pct_reversed": 100.0 * n_R5_reversed / max(n_R5_total, 1),
        "interpretation": (
            "complete_barrier" if m_b1 > 0.99
            else "partial_barrier" if m_b1 > 0.5
            else "resolved" if m_b1 < 0.2
            else "moderate"
        ),
    }


def ap_blending_alpha(
    beta: np.ndarray,
    beta_0: float = 1.0,
    k: float = 5.0,
) -> np.ndarray:
    """Compute AP blending function alpha(beta; beta_0, k).

    alpha(beta) = max(0, sigma(k(beta - beta_0)) - sigma(-k*beta_0))
    """
    offset = 1.0 / (1.0 + math.exp(k * beta_0))
    raw = 1.0 / (1.0 + np.exp(-k * (beta - beta_0))) - offset
    return np.maximum(raw, 0.0)


def compute_regime_leakage(
    beta_values: np.ndarray,
    regimes: list[str],
    beta_0: float = 1.0,
    k: float = 5.0,
    threshold: float = 0.01,
) -> dict:
    """Barrier 2: Regime leakage metric.

    M_B2 = fraction of R1+R2 profiles where alpha > threshold.
    Also reports per-regime statistics.
    """
    alpha = ap_blending_alpha(beta_values, beta_0, k)

    per_regime = {}
    for regime in ["R1", "R2", "R3", "R4", "R5"]:
        mask = np.array([r == regime for r in regimes])
        if not mask.any():
            continue
        regime_alpha = alpha[mask]
        per_regime[regime] = {
            "n_profiles": int(mask.sum()),
            "alpha_mean": float(regime_alpha.mean()),
            "alpha_median": float(np.median(regime_alpha)),
            "pct_above_threshold": float(
                100.0 * (regime_alpha > threshold).sum() / mask.sum()
            ),
        }

    r1_mask = np.array([r == "R1" for r in regimes])
    r2_mask = np.array([r == "R2" for r in regimes])
    eq_mask = r1_mask | r2_mask
    n_eq = eq_mask.sum()
    if n_eq > 0:
        m_b2 = float((alpha[eq_mask] > threshold).sum() / n_eq)
    else:
        m_b2 = 0.0

    return {
        "M_B2": m_b2,
        "beta_0": beta_0,
        "k": k,
        "threshold": threshold,
        "n_equilibrium": int(n_eq),
        "per_regime": per_regime,
    }


def compute_retau_cliff(
    retau_values: np.ndarray,
    model_rmse_per_profile: np.ndarray,
    spalding_rmse_per_profile: np.ndarray,
    bands: list[tuple[float, float]] | None = None,
) -> dict:
    """Barrier 3: Re_tau generalization cliff metric.

    M_B3 = max_band(model/spalding ratio) / min_band(model/spalding ratio)
    on the provided profiles. A value of 1.0 means uniform performance;
    larger values indicate a cliff.
    """
    if bands is None:
        bands = [(180, 400), (400, 1000), (1000, 3000), (3000, float("inf"))]

    band_results = []
    for lo, hi in bands:
        mask = (retau_values >= lo) & (retau_values < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        model_rmse = float(np.sqrt(np.mean(model_rmse_per_profile[mask] ** 2)))
        spalding_rmse = float(np.sqrt(np.mean(spalding_rmse_per_profile[mask] ** 2)))
        ratio = model_rmse / max(spalding_rmse, 1e-10)
        improvement = 100.0 * (1.0 - ratio)
        band_results.append({
            "band": f"Re{lo}-{hi}" if hi < float("inf") else f"Re{lo}+",
            "n_profiles": n,
            "model_rmse": model_rmse,
            "spalding_rmse": spalding_rmse,
            "ratio": ratio,
            "improvement_pct": improvement,
        })

    ratios = [b["ratio"] for b in band_results]
    if len(ratios) >= 2:
        m_b3 = max(ratios) / max(min(ratios), 1e-10)
    else:
        m_b3 = 1.0

    best_band = min(band_results, key=lambda b: b["ratio"]) if band_results else None
    worst_band = max(band_results, key=lambda b: b["ratio"]) if band_results else None

    return {
        "M_B3": m_b3,
        "bands": band_results,
        "best_band": best_band["band"] if best_band else None,
        "worst_band": worst_band["band"] if worst_band else None,
        "interpretation": (
            "no_cliff" if m_b3 < 2.0
            else "mild_cliff" if m_b3 < 5.0
            else "severe_cliff" if m_b3 < 20.0
            else "catastrophic_cliff"
        ),
    }


def gate_calibration_sweep(
    beta_values: np.ndarray,
    regimes: list[str],
    beta_0_range: list[float] | None = None,
    k: float = 5.0,
    threshold: float = 0.01,
) -> list[dict]:
    """Sweep beta_0 and compute leakage metric at each value.

    Returns list of leakage results for each beta_0.
    """
    if beta_0_range is None:
        beta_0_range = [0.5, 1.0, 2.0, 3.0, 5.0]

    results = []
    for beta_0 in beta_0_range:
        leakage = compute_regime_leakage(beta_values, regimes, beta_0, k, threshold)
        results.append(leakage)
    return results


def three_barrier_summary(
    b1_result: dict,
    b2_result: dict,
    b3_result: dict,
) -> dict:
    """Combine all three barrier metrics into a single diagnostic summary."""
    return {
        "barrier_1_monotonicity": {
            "metric": b1_result["M_B1"],
            "status": b1_result["interpretation"],
        },
        "barrier_2_regime_leakage": {
            "metric": b2_result["M_B2"],
            "beta_0": b2_result["beta_0"],
            "status": "controlled" if b2_result["M_B2"] < 0.05 else "significant",
        },
        "barrier_3_retau_cliff": {
            "metric": b3_result["M_B3"],
            "status": b3_result["interpretation"],
        },
        "overall_assessment": _overall_assessment(b1_result, b2_result, b3_result),
    }


def _overall_assessment(b1: dict, b2: dict, b3: dict) -> str:
    resolved = []
    unresolved = []
    if b1["M_B1"] < 0.2:
        resolved.append("B1(monotonicity)")
    else:
        unresolved.append("B1(monotonicity)")
    if b2["M_B2"] < 0.05:
        resolved.append("B2(leakage)")
    else:
        unresolved.append("B2(leakage)")
    if b3["M_B3"] < 5.0:
        resolved.append("B3(Re_tau)")
    else:
        unresolved.append("B3(Re_tau)")

    if not unresolved:
        return "All barriers resolved"
    return f"Resolved: {', '.join(resolved)}. Open: {', '.join(unresolved)}"
