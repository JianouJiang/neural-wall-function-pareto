"""AP Convex Blend training: 2-stage protocol for FormulationDirectAP.

Stage 1: Full-dataset convergence (all regimes, uniform weights)
Stage 2: Separation-focused fine-tuning (upweighted R4/R5, stronger sign loss)

Usage:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u codes/neural_ode/train_ap_dnwf.py [--seed 42] [--stage 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.neural_ode.data_loader import load_training_data, load_holdout_data
from codes.neural_ode.evaluation import (
    classify_regime,
    evaluate_formulation,
    evaluate_spalding,
)
from codes.neural_ode.formulations import FormulationDirectAP
from codes.neural_ode.training import TrainConfig, train_direct


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "ap_dnwf"


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def full_evaluation(model, profiles, holdout_dict, device):
    eval_train = evaluate_formulation(model, profiles, device=device)
    eval_spalding = evaluate_spalding(profiles, device=device)

    holdout_results = {}
    for geo_key, h_profiles in holdout_dict.items():
        if not h_profiles:
            continue
        h_eval = evaluate_formulation(model, h_profiles, device=device)
        h_sp = evaluate_spalding(h_profiles, device=device)
        holdout_results[geo_key] = {
            "n_profiles": len(h_profiles),
            "model_rmse": h_eval.overall_rmse,
            "spalding_rmse": h_sp.overall_rmse,
            "per_regime": dict(h_eval.per_regime),
            "sign_accuracy": h_eval.sign_accuracy,
        }

    return eval_train, eval_spalding, holdout_results


def print_eval(eval_train, eval_spalding, stage_name, seed):
    print(f"\n  {stage_name} seed {seed}:")
    print(f"    Train RMSE: {eval_train.overall_rmse:.4f} (Spalding: {eval_spalding.overall_rmse:.4f})")
    for r in sorted(eval_train.per_regime.keys()):
        sp_r = eval_spalding.per_regime.get(r, float("nan"))
        print(f"      {r}: {eval_train.per_regime[r]:.4f} (Spalding: {sp_r:.4f})")
    print(f"    Sign accuracy: {eval_train.sign_accuracy:.4f}")
    for r in sorted(eval_train.sign_accuracy_per_regime.keys()):
        print(f"      {r}: {eval_train.sign_accuracy_per_regime[r]:.4f}")


def run_stage1(seed: int, profiles: list, holdout_flat: list, holdout_dict: dict, device: str) -> dict:
    """Stage 1: Full-dataset convergence with uniform regime weights."""
    stage_dir = RESULTS_DIR / f"stage1_seed{seed}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_features = profiles[0].features.shape[0]
    model = FormulationDirectAP(
        n_features=n_features,
        geo_dim=16,
        hidden_dim=64,
        n_layers=3,
        beta_0=1.0,
        k=5.0,
        dropout=0.0,
    )
    print(f"  Stage 1 parameters: {count_params(model):,}")

    config = TrainConfig(
        lr=1e-3,
        epochs=500,
        scheduler_T_max=500,
        print_every=10,
        device=device,
        yplus_augment=True,
        yplus_match_values=[30.0, 50.0, 100.0, 150.0, 300.0],
        train_grid=None,
        warmup_epochs=10,
        warmup_lr=1e-4,
        max_grad_norm=1.0,
        convergence_window=50,
        convergence_threshold=0.001,
        sign_loss_weight=1.0,
        geometry_balance=True,
        holdout_patience=50,
        weight_decay=0.0,
        spalding_floor_weight=0.0,
    )

    t0 = time.time()
    result = train_direct(model, profiles, config, holdout_profiles=holdout_flat)
    elapsed = time.time() - t0

    torch.save(model.state_dict(), stage_dir / "model.pt")

    eval_train, eval_spalding, holdout_results = full_evaluation(
        model, profiles, holdout_dict, device
    )
    print_eval(eval_train, eval_spalding, "Stage 1", seed)

    stage1_results = {
        "seed": seed,
        "params": count_params(model),
        "epochs_trained": len(result.loss_history),
        "training_time_s": elapsed,
        "final_loss": result.final_loss,
        "best_epoch": result.best_epoch,
        "best_holdout_loss": result.best_holdout_loss,
        "eval_train_rmse": eval_train.overall_rmse,
        "eval_train_per_regime": dict(eval_train.per_regime),
        "sign_accuracy": eval_train.sign_accuracy,
        "sign_per_regime": dict(eval_train.sign_accuracy_per_regime),
        "spalding_rmse": eval_spalding.overall_rmse,
        "spalding_per_regime": dict(eval_spalding.per_regime),
        "holdout": holdout_results,
        "loss_history": result.loss_history,
    }

    with open(stage_dir / "results.json", "w") as f:
        json.dump(stage1_results, f, indent=2)

    print(f"  Stage 1 seed {seed} complete: {elapsed:.1f}s ({elapsed / 3600:.2f} hrs)")
    return stage1_results


def run_stage2(seed: int, profiles: list, holdout_flat: list, holdout_dict: dict, device: str) -> dict:
    """Stage 2: Separation-focused fine-tuning with upweighted R4/R5."""
    stage_dir = RESULTS_DIR / f"stage2_seed{seed}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    stage1_path = RESULTS_DIR / f"stage1_seed{seed}" / "model.pt"
    if not stage1_path.exists():
        raise FileNotFoundError(f"Stage 1 model not found: {stage1_path}. Run Stage 1 first.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_features = profiles[0].features.shape[0]
    model = FormulationDirectAP(
        n_features=n_features,
        geo_dim=16,
        hidden_dim=64,
        n_layers=3,
        beta_0=1.0,
        k=5.0,
        dropout=0.0,
    )

    state = torch.load(stage1_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    print(f"  Stage 2: loaded Stage 1 model, {count_params(model):,} params")

    config = TrainConfig(
        lr=2e-4,
        epochs=300,
        scheduler_T_max=300,
        print_every=10,
        device=device,
        yplus_augment=True,
        yplus_match_values=[30.0, 50.0, 100.0, 150.0, 300.0],
        train_grid=None,
        warmup_epochs=5,
        warmup_lr=5e-5,
        max_grad_norm=1.0,
        convergence_window=50,
        convergence_threshold=0.001,
        sign_loss_weight=5.0,
        geometry_balance=True,
        holdout_patience=40,
        weight_decay=0.0,
        spalding_floor_weight=0.0,
        regime_weights={"R1": 0.5, "R2": 0.5, "R3": 2.0, "R4": 5.0, "R5": 5.0},
    )

    t0 = time.time()
    result = train_direct(model, profiles, config, holdout_profiles=holdout_flat)
    elapsed = time.time() - t0

    torch.save(model.state_dict(), stage_dir / "model.pt")

    eval_train, eval_spalding, holdout_results = full_evaluation(
        model, profiles, holdout_dict, device
    )
    print_eval(eval_train, eval_spalding, "Stage 2", seed)

    stage2_results = {
        "seed": seed,
        "params": count_params(model),
        "epochs_trained": len(result.loss_history),
        "training_time_s": elapsed,
        "final_loss": result.final_loss,
        "best_epoch": result.best_epoch,
        "best_holdout_loss": result.best_holdout_loss,
        "eval_train_rmse": eval_train.overall_rmse,
        "eval_train_per_regime": dict(eval_train.per_regime),
        "sign_accuracy": eval_train.sign_accuracy,
        "sign_per_regime": dict(eval_train.sign_accuracy_per_regime),
        "spalding_rmse": eval_spalding.overall_rmse,
        "spalding_per_regime": dict(eval_spalding.per_regime),
        "holdout": holdout_results,
        "loss_history": result.loss_history,
    }

    with open(stage_dir / "results.json", "w") as f:
        json.dump(stage2_results, f, indent=2)

    print(f"  Stage 2 seed {seed} complete: {elapsed:.1f}s ({elapsed / 3600:.2f} hrs)")
    return stage2_results


def main() -> None:
    parser = argparse.ArgumentParser(description="AP Convex Blend 2-stage training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", type=int, default=0,
                        help="Run specific stage (1/2), or 0 for both sequentially")
    parser.add_argument("--all-seeds", action="store_true",
                        help="Run all 3 seeds (42, 123, 7)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Results dir: {RESULTS_DIR}")

    print("\n" + "=" * 60)
    print("Loading data")
    print("=" * 60)

    profiles = load_training_data(y_plus_max=300.0)
    holdout_dict = load_holdout_data(y_plus_max=300.0)
    holdout_flat = []
    for ps in holdout_dict.values():
        holdout_flat.extend(ps)

    print(f"  Training profiles: {len(profiles)}")
    print(f"  Holdout profiles: {len(holdout_flat)}")

    geo_counts: dict[str, int] = {}
    regime_counts: dict[str, int] = {}
    for p in profiles:
        geo_counts[p.geometry_key] = geo_counts.get(p.geometry_key, 0) + 1
        regime_counts[classify_regime(p)] = regime_counts.get(classify_regime(p), 0) + 1
    print(f"  Geometries: {json.dumps(geo_counts, indent=4)}")
    print(f"  Regimes: {json.dumps(regime_counts, indent=4)}")

    seeds = [42, 123, 7] if args.all_seeds else [args.seed]
    t_global = time.time()

    for seed in seeds:
        print(f"\n{'#' * 60}")
        print(f"  SEED {seed}")
        print(f"{'#' * 60}")

        if args.stage == 0 or args.stage == 1:
            print(f"\n{'=' * 60}")
            print(f"STAGE 1: Full-Dataset Convergence (seed={seed})")
            print(f"{'=' * 60}")
            run_stage1(seed, profiles, holdout_flat, holdout_dict, device)

        if args.stage == 0 or args.stage == 2:
            print(f"\n{'=' * 60}")
            print(f"STAGE 2: Separation-Focused Fine-Tuning (seed={seed})")
            print(f"{'=' * 60}")
            run_stage2(seed, profiles, holdout_flat, holdout_dict, device)

    total_time = time.time() - t_global
    print(f"\n{'=' * 60}")
    print(f"COMPLETE: {total_time:.1f}s ({total_time / 3600:.2f} hours)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
