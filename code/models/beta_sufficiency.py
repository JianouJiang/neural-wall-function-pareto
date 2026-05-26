"""β-sufficiency condition validation (Proposition 1).

Analyzes Clauser parameter distributions per geometry and validates
the β-sufficiency prediction against LOGO cross-validation outcomes.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.neural_ode.data_loader import TRAINING_SETS, _load_npz_profiles


GATE_K = 5.0
GATE_BETA0 = 1.0

LOGO_FOLDS = {
    "periodic_hills": {
        "held_out": "periodic_hills",
        "pg_driven": True,
        "measured_improvement": 0.874,
        "description": "Smooth PG-driven separation; β varies 0–15",
    },
    "bfs_dns": {
        "held_out": "bfs_dns",
        "pg_driven": False,
        "measured_improvement": -0.127,
        "description": "Geometry-forced separation at step corner",
    },
    "nasa_hump": {
        "held_out": "nasa_hump",
        "pg_driven": None,
        "measured_improvement": 0.0,
        "description": "Marginal; mild separation with narrow β band",
    },
}


def beta_to_alpha(beta: np.ndarray) -> np.ndarray:
    """Map β_Clauser to gate activation α(β) using the AP-DNWF gate."""
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    offset = _sigmoid(-GATE_K * GATE_BETA0)
    return np.maximum(0.0, _sigmoid(GATE_K * (np.abs(beta) - GATE_BETA0)) - offset)


def extract_beta_per_geometry(verbose: bool = True) -> dict[str, np.ndarray]:
    """Load all training profiles and extract β_Clauser per geometry."""
    beta_by_geom: dict[str, list[float]] = defaultdict(list)

    for geom_key, npz_paths in TRAINING_SETS.items():
        for npz_path in npz_paths:
            if not npz_path.exists():
                continue
            profiles = _load_npz_profiles(npz_path, geometry_key=geom_key)
            for p in profiles:
                beta = float(p.features[2])
                beta_by_geom[geom_key].append(beta)

    result = {k: np.array(v) for k, v in beta_by_geom.items()}
    if verbose:
        print(f"{'='*60}")
        print(f"β-DISTRIBUTION PER GEOMETRY")
        print(f"{'='*60}")
        print(f"{'Geometry':25s} {'n':>5s} {'β_min':>8s} {'β_max':>8s} {'β_mean':>8s} {'α_mean':>8s} {'α_max':>8s}")
        print(f"{'-'*78}")
        for geom in sorted(result.keys()):
            b = result[geom]
            a = beta_to_alpha(b)
            print(f"{geom:25s} {len(b):5d} {np.min(b):8.2f} {np.max(b):8.2f} "
                  f"{np.mean(b):8.2f} {np.mean(a):8.4f} {np.max(a):8.4f}")

    return result


def compute_overlap(
    held_out_beta: np.ndarray,
    training_beta: np.ndarray,
) -> dict:
    """Compute overlap statistics between held-out and training β distributions.

    Uses α-space (gate activation) for coverage, since the gate saturates
    and raw β differences above saturation are irrelevant.
    """
    from scipy.stats import ks_2samp

    train_min = float(np.percentile(training_beta, 1))
    train_max = float(np.percentile(training_beta, 99))

    held_alpha = beta_to_alpha(held_out_beta)
    train_alpha = beta_to_alpha(training_beta)

    train_alpha_min = float(np.percentile(train_alpha, 1))
    train_alpha_max = float(np.percentile(train_alpha, 99))

    in_range = np.sum(
        (held_alpha >= train_alpha_min) & (held_alpha <= train_alpha_max)
    )
    alpha_coverage = float(in_range / len(held_alpha)) if len(held_alpha) > 0 else 0.0

    ks_stat, ks_pval = ks_2samp(held_alpha, train_alpha)

    return {
        "train_beta_range": (train_min, train_max),
        "train_alpha_range": (train_alpha_min, train_alpha_max),
        "held_out_n": len(held_out_beta),
        "alpha_coverage_fraction": alpha_coverage,
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_pval),
    }


def validate_beta_sufficiency(verbose: bool = True) -> dict:
    """Run the full β-sufficiency validation against LOGO folds."""
    beta_by_geom = extract_beta_per_geometry(verbose=verbose)

    results = {}

    if verbose:
        print(f"\n{'='*60}")
        print(f"β-SUFFICIENCY VALIDATION (Proposition 1)")
        print(f"{'='*60}")

    for fold_key, fold_info in LOGO_FOLDS.items():
        held_out_geom = fold_info["held_out"]
        if held_out_geom not in beta_by_geom:
            if verbose:
                print(f"\n  [skip] {held_out_geom} not in loaded data")
            continue

        held_out_beta = beta_by_geom[held_out_geom]
        training_geoms = [g for g in beta_by_geom.keys() if g != held_out_geom]
        training_beta = np.concatenate([beta_by_geom[g] for g in training_geoms])

        overlap = compute_overlap(held_out_beta, training_beta)

        pg_driven = fold_info["pg_driven"]
        coverage_ok = overlap["alpha_coverage_fraction"] > 0.8
        measured = fold_info["measured_improvement"]

        if pg_driven is True and coverage_ok:
            predicted = "improvement"
        elif pg_driven is False:
            predicted = "regression"
        elif pg_driven is None or not coverage_ok:
            predicted = "~zero"
        else:
            predicted = "improvement"

        if measured > 0.1:
            actual = "improvement"
        elif measured < -0.05:
            actual = "regression"
        else:
            actual = "~zero"

        correct = predicted == actual

        held_alpha = beta_to_alpha(held_out_beta)
        train_alpha = beta_to_alpha(training_beta)

        fold_result = {
            "held_out": held_out_geom,
            "n_held_out_profiles": len(held_out_beta),
            "held_out_beta_range": (float(np.min(held_out_beta)), float(np.max(held_out_beta))),
            "held_out_beta_mean": float(np.mean(held_out_beta)),
            "held_out_alpha_range": (float(np.min(held_alpha)), float(np.max(held_alpha))),
            "training_beta_range": overlap["train_beta_range"],
            "training_alpha_range": overlap["train_alpha_range"],
            "alpha_coverage_fraction": overlap["alpha_coverage_fraction"],
            "ks_statistic": overlap["ks_statistic"],
            "ks_pvalue": overlap["ks_pvalue"],
            "pg_driven": pg_driven,
            "condition_a": coverage_ok,
            "condition_b": pg_driven,
            "predicted_outcome": predicted,
            "measured_improvement": measured,
            "actual_outcome": actual,
            "prediction_correct": correct,
        }
        results[fold_key] = fold_result

        if verbose:
            print(f"\n--- Fold: hold out {held_out_geom} ---")
            print(f"  Held-out β range: [{np.min(held_out_beta):.2f}, {np.max(held_out_beta):.2f}]")
            print(f"  Held-out α range: [{np.min(held_alpha):.4f}, {np.max(held_alpha):.4f}]")
            print(f"  Training β range: [{overlap['train_beta_range'][0]:.2f}, {overlap['train_beta_range'][1]:.2f}]")
            print(f"  Training α range: [{overlap['train_alpha_range'][0]:.4f}, {overlap['train_alpha_range'][1]:.4f}]")
            print(f"  α-coverage (a): {overlap['alpha_coverage_fraction']:.1%} {'✓' if coverage_ok else '✗'}")
            print(f"  PG-driven (b):  {pg_driven} {'✓' if pg_driven else '✗' if pg_driven is False else '?'}")
            print(f"  KS(α):          {overlap['ks_statistic']:.4f} (p={overlap['ks_pvalue']:.4f})")
            print(f"  Predicted: {predicted}")
            print(f"  Measured:  {measured:+.1%} → {actual}")
            print(f"  Correct:   {'✓' if correct else '✗'}")

    all_correct = all(r["prediction_correct"] for r in results.values())

    if verbose:
        print(f"\n{'='*60}")
        print(f"SUMMARY: {sum(r['prediction_correct'] for r in results.values())}/{len(results)} folds correctly predicted")
        print(f"Proposition 1 validated: {'YES' if all_correct else 'NO'}")
        print(f"{'='*60}")

    output = {
        "folds": results,
        "all_correct": all_correct,
        "n_correct": sum(r["prediction_correct"] for r in results.values()),
        "n_folds": len(results),
        "beta_per_geometry": {
            geom: {
                "n": len(b),
                "min": float(np.min(b)),
                "max": float(np.max(b)),
                "mean": float(np.mean(b)),
                "median": float(np.median(b)),
                "std": float(np.std(b)),
                "frac_gt_2": float(np.mean(b > 2.0)),
            }
            for geom, b in beta_by_geom.items()
        },
    }

    out_path = Path(__file__).resolve().parents[1] / "results" / "beta_sufficiency_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    if verbose:
        print(f"\nResults saved to {out_path}")

    return output


if __name__ == "__main__":
    validate_beta_sufficiency(verbose=True)
