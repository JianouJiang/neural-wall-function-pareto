"""Evaluate classical wall-function baselines: Spalding, Reichardt, Werner-Wengle."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import torch

from codes.neural_ode.data_loader import load_incremental, load_holdout_data
from codes.neural_ode.evaluation import (
    evaluate_spalding,
    evaluate_classical,
    reichardt_U_plus,
    werner_wengle_U_plus,
    classify_regime,
)


def eval_to_dict(er):
    return {
        "overall_rmse": er.overall_rmse,
        "per_regime": er.per_regime,
        "sign_accuracy": er.sign_accuracy,
        "sign_accuracy_per_regime": er.sign_accuracy_per_regime,
        "n_profiles": len(er.per_profile),
    }


def main():
    level = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    device = "cpu"

    print(f"Loading training data (level {level})...")
    train_profiles = load_incremental(level=level)
    regime_counts = {}
    for p in train_profiles:
        r = classify_regime(p)
        regime_counts[r] = regime_counts.get(r, 0) + 1
    print(f"  {len(train_profiles)} profiles, regimes: {regime_counts}")

    print("Loading holdout data...")
    holdout_data = load_holdout_data()
    for geo, profiles in holdout_data.items():
        print(f"  {geo}: {len(profiles)} profiles")

    results = {"level": level, "n_train": len(train_profiles), "regime_counts": regime_counts}

    for name, fn in [("spalding", None), ("reichardt", reichardt_U_plus), ("werner_wengle", werner_wengle_U_plus)]:
        print(f"\nEvaluating {name}...")
        if name == "spalding":
            train_eval = evaluate_spalding(train_profiles, device=device)
        else:
            train_eval = evaluate_classical(train_profiles, fn, device=device)

        results[name] = {"train": eval_to_dict(train_eval), "holdout": {}}
        print(f"  Train RMSE: {train_eval.overall_rmse:.4f}")
        print(f"  Per-regime: {train_eval.per_regime}")
        print(f"  Sign accuracy: {train_eval.sign_accuracy:.2%}")

        for geo, profiles in holdout_data.items():
            if name == "spalding":
                holdout_eval = evaluate_spalding(profiles, device=device)
            else:
                holdout_eval = evaluate_classical(profiles, fn, device=device)
            results[name]["holdout"][geo] = eval_to_dict(holdout_eval)
            print(f"  {geo}: RMSE={holdout_eval.overall_rmse:.4f}")

    out_path = Path(__file__).resolve().parent.parent / "results" / "classical_baselines.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
