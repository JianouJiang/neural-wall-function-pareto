"""GR-DNWF Training: Gaussian-Ramp gate variant of AP-DNWF.

2-stage protocol identical to AP-DNWF (train_ap_dnwf.py):
  Stage 1: Full-dataset convergence (500 epochs, uniform regime weights)
  Stage 2: Separation-focused fine-tuning (300 epochs, upweighted R4/R5)

Runs 5 seeds × 3 sigma values (ablation) + LOGO cross-validation.

Usage:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nohup python3 -u codes/train_gr_dnwf.py \
        --mode full 2>&1 | tee codes/results/gr_dnwf/training.log &
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codes.neural_ode.data_loader import load_training_data, load_holdout_data, N_FEATURES
from codes.neural_ode.evaluation import (
    classify_regime,
    compute_regime_balanced_weights,
    evaluate_formulation,
    evaluate_spalding,
    extract_alpha_profile,
    EvalResult,
)
from codes.neural_ode.formulations import FormulationDirectAPgr, FormulationDirectAP
from codes.neural_ode.training import ProfileData, TrainConfig, train_direct

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "gr_dnwf"
SEEDS = [0, 1, 2, 3, 4]
SIGMA_VALUES = [0.3, 0.5, 1.0]
LOGO_FOLDS = ["periodic_hills", "bfs_dns", "nasa_hump"]


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def eval_to_dict(er: EvalResult) -> dict:
    return {
        "overall_rmse": er.overall_rmse,
        "per_regime": dict(er.per_regime),
        "sign_accuracy": er.sign_accuracy,
        "sign_accuracy_per_regime": dict(er.sign_accuracy_per_regime),
        "n_profiles": len(er.per_profile),
    }


def create_gr_dnwf(sigma: float = 0.5) -> FormulationDirectAPgr:
    return FormulationDirectAPgr(
        n_features=N_FEATURES,
        geo_dim=16,
        hidden_dim=64,
        n_layers=3,
        beta_0=0.5,
        sigma=sigma,
        dropout=0.0,
    )


def create_ap_dnwf() -> FormulationDirectAP:
    return FormulationDirectAP(
        n_features=N_FEATURES,
        geo_dim=16,
        hidden_dim=64,
        n_layers=3,
        beta_0=1.0,
        k=5.0,
        dropout=0.0,
    )


def full_evaluation(model, profiles, holdout_dict, device):
    eval_train = evaluate_formulation(model, profiles, device=device)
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
            "sign_per_regime": dict(h_eval.sign_accuracy_per_regime),
        }
    return eval_train, holdout_results


def run_2stage(
    seed: int,
    sigma: float,
    profiles: list[ProfileData],
    holdout_flat: list[ProfileData],
    holdout_dict: dict[str, list[ProfileData]],
    device: str,
    out_dir: Path,
) -> dict:
    """Run 2-stage training for one seed/sigma combination."""
    tag = f"sigma{sigma:.1f}_seed{seed}"
    run_dir = out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  GR-DNWF {tag}  (started {time.strftime('%H:%M:%S')})")
    print(f"{'='*70}")

    # --- Stage 1: Full-dataset convergence ---
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = create_gr_dnwf(sigma=sigma)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")

    config_s1 = TrainConfig(
        lr=1e-3,
        epochs=500,
        scheduler_T_max=500,
        print_every=25,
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
    result_s1 = train_direct(model, profiles, config_s1, holdout_profiles=holdout_flat)
    s1_time = time.time() - t0

    torch.save(model.state_dict(), run_dir / "stage1_model.pt")
    print(f"  Stage 1: {s1_time:.1f}s, loss={result_s1.final_loss:.6e}, "
          f"best_epoch={result_s1.best_epoch}")

    # --- Stage 2: Separation-focused fine-tuning ---
    torch.manual_seed(seed + 1000)
    np.random.seed(seed + 1000)

    config_s2 = TrainConfig(
        lr=2e-4,
        epochs=300,
        scheduler_T_max=300,
        print_every=25,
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
    result_s2 = train_direct(model, profiles, config_s2, holdout_profiles=holdout_flat)
    s2_time = time.time() - t0

    torch.save(model.state_dict(), run_dir / "stage2_model.pt")
    print(f"  Stage 2: {s2_time:.1f}s, loss={result_s2.final_loss:.6e}, "
          f"best_epoch={result_s2.best_epoch}")

    # --- Evaluation ---
    eval_train, holdout_results = full_evaluation(model, profiles, holdout_dict, device)
    alpha_info = extract_alpha_profile(model, profiles, device=device)
    alpha_summary = {}
    for regime, vals in alpha_info.items():
        alpha_summary[regime] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    print(f"  Final RMSE: {eval_train.overall_rmse:.4f}, "
          f"sign: {eval_train.sign_accuracy:.2%}")
    print(f"  Per-regime: {eval_train.per_regime}")
    print(f"  Sign per-regime: {eval_train.sign_accuracy_per_regime}")
    for geo, hr in holdout_results.items():
        print(f"  Holdout {geo}: RMSE={hr['model_rmse']:.4f}, sign={hr['sign_accuracy']:.2%}")

    run_result = {
        "tag": tag,
        "seed": seed,
        "sigma": sigma,
        "n_params": n_params,
        "stage1": {
            "epochs_trained": len(result_s1.loss_history),
            "best_epoch": result_s1.best_epoch,
            "final_loss": result_s1.final_loss,
            "best_holdout_loss": result_s1.best_holdout_loss,
            "time_s": s1_time,
            "loss_history_last20": result_s1.loss_history[-20:],
        },
        "stage2": {
            "epochs_trained": len(result_s2.loss_history),
            "best_epoch": result_s2.best_epoch,
            "final_loss": result_s2.final_loss,
            "best_holdout_loss": result_s2.best_holdout_loss,
            "time_s": s2_time,
            "loss_history_last20": result_s2.loss_history[-20:],
        },
        "eval_train": eval_to_dict(eval_train),
        "holdout": holdout_results,
        "alpha_summary": alpha_summary,
    }

    with open(run_dir / "results.json", "w") as f:
        json.dump(run_result, f, indent=2)

    return run_result


def run_logo_fold(
    held_out_geo: str,
    all_profiles: list[ProfileData],
    sigma: float,
    seeds: list[int],
    device: str,
) -> dict | None:
    """Run one LOGO fold with GR-DNWF."""
    geometry_groups: dict[str, list[ProfileData]] = {}
    for p in all_profiles:
        geometry_groups.setdefault(p.geometry_key, []).append(p)

    if held_out_geo not in geometry_groups:
        print(f"  WARNING: {held_out_geo} not in data. Available: {sorted(geometry_groups.keys())}")
        return None

    held_out_profiles = geometry_groups[held_out_geo]
    train_profiles = [
        p for geo, profs in geometry_groups.items()
        if geo != held_out_geo for p in profs
    ]

    print(f"\n  LOGO fold: holdout={held_out_geo} "
          f"(train={len(train_profiles)}, test={len(held_out_profiles)})")

    regime_weights = compute_regime_balanced_weights(train_profiles)

    config = TrainConfig(
        lr=1e-3,
        epochs=500,
        scheduler_T_max=500,
        print_every=50,
        device=device,
        yplus_augment=True,
        yplus_match_values=[30.0, 50.0, 100.0, 150.0, 300.0],
        train_grid=None,
        warmup_epochs=10,
        warmup_lr=1e-4,
        max_grad_norm=1.0,
        sign_loss_weight=1.0,
        geometry_balance=True,
        holdout_patience=50,
        weight_decay=0.0,
        regime_weights=regime_weights,
    )

    seed_results = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = create_gr_dnwf(sigma=sigma)
        t0 = time.time()
        train_result = train_direct(model, train_profiles, config, holdout_profiles=held_out_profiles)
        train_time = time.time() - t0

        holdout_eval = evaluate_formulation(model, held_out_profiles, device=device)
        print(f"    seed {seed}: RMSE={holdout_eval.overall_rmse:.4f}, "
              f"sign={holdout_eval.sign_accuracy:.4f} ({train_time:.0f}s)")

        seed_results.append({
            "seed": seed,
            "holdout_rmse": float(holdout_eval.overall_rmse),
            "holdout_sign_accuracy": float(holdout_eval.sign_accuracy),
            "holdout_per_regime": dict(holdout_eval.per_regime),
            "holdout_sign_per_regime": dict(holdout_eval.sign_accuracy_per_regime),
            "train_time_s": train_time,
            "best_epoch": train_result.best_epoch,
        })

    rmses = [r["holdout_rmse"] for r in seed_results]
    signs = [r["holdout_sign_accuracy"] for r in seed_results]

    spalding_eval = evaluate_spalding(held_out_profiles, device=device)

    return {
        "held_out_geometry": held_out_geo,
        "n_train": len(train_profiles),
        "n_holdout": len(held_out_profiles),
        "seed_results": seed_results,
        "mean_rmse": float(np.mean(rmses)),
        "std_rmse": float(np.std(rmses)),
        "mean_sign": float(np.mean(signs)),
        "std_sign": float(np.std(signs)),
        "spalding_rmse": float(spalding_eval.overall_rmse),
        "spalding_sign": float(spalding_eval.sign_accuracy),
        "improvement_over_spalding": float(1.0 - np.mean(rmses) / max(spalding_eval.overall_rmse, 1e-10)),
    }


def run_full_training(device: str):
    """Run the complete GR-DNWF experiment: ablation + LOGO."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GR-DNWF FULL TRAINING PROTOCOL")
    print(f"  Seeds: {SEEDS}")
    print(f"  Sigma values: {SIGMA_VALUES}")
    print(f"  LOGO folds: {LOGO_FOLDS}")
    print(f"  Device: {device}")
    print(f"  Output: {RESULTS_DIR}")
    print("=" * 70)

    # --- Load data ---
    print("\nLoading training data...")
    profiles = load_training_data(y_plus_max=300.0)
    holdout_dict = load_holdout_data(y_plus_max=300.0)
    holdout_flat = [p for ps in holdout_dict.values() for p in ps]

    print(f"  Training profiles: {len(profiles)}")
    print(f"  Holdout profiles: {len(holdout_flat)}")

    regime_counts: dict[str, int] = {}
    for p in profiles:
        r = classify_regime(p)
        regime_counts[r] = regime_counts.get(r, 0) + 1
    print(f"  Regimes: {regime_counts}")

    # --- Spalding baseline ---
    print("\nEvaluating Spalding baseline...")
    spalding_eval = evaluate_spalding(profiles, device=device)
    print(f"  Spalding RMSE: {spalding_eval.overall_rmse:.4f}")
    print(f"  Spalding per-regime: {spalding_eval.per_regime}")
    print(f"  Spalding sign: {spalding_eval.sign_accuracy:.4f}")

    spalding_holdout = {}
    for geo, ps in holdout_dict.items():
        sr = evaluate_spalding(ps, device=device)
        spalding_holdout[geo] = eval_to_dict(sr)

    # --- Part 1: σ-ablation with 5 seeds (2-stage protocol) ---
    print(f"\n{'#'*70}")
    print("PART 1: σ-ABLATION (5 seeds × 3 σ values = 15 runs)")
    print(f"{'#'*70}")

    all_ablation_results = []
    t_global = time.time()
    total_runs = len(SIGMA_VALUES) * len(SEEDS)
    completed = 0

    for sigma in SIGMA_VALUES:
        for seed in SEEDS:
            completed += 1
            print(f"\n>>> Run {completed}/{total_runs} (σ={sigma}, seed={seed})")
            result = run_2stage(
                seed=seed, sigma=sigma,
                profiles=profiles,
                holdout_flat=holdout_flat,
                holdout_dict=holdout_dict,
                device=device,
                out_dir=RESULTS_DIR / "ablation",
            )
            all_ablation_results.append(result)

            elapsed = time.time() - t_global
            eta = elapsed / completed * (total_runs - completed)
            print(f"  Progress: {completed}/{total_runs}, "
                  f"elapsed={elapsed/60:.1f}min, ETA={eta/60:.1f}min")

    # --- Part 2: LOGO cross-validation (default σ=0.5 only) ---
    print(f"\n{'#'*70}")
    print("PART 2: LOGO CROSS-VALIDATION (σ=0.5, 3 folds × 5 seeds)")
    print(f"{'#'*70}")

    logo_results = []
    for geo in LOGO_FOLDS:
        result = run_logo_fold(geo, profiles, sigma=0.5, seeds=SEEDS, device=device)
        if result is not None:
            logo_results.append(result)

    total_time = time.time() - t_global

    # --- Compile final results ---
    compiled = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_time_s": total_time,
            "total_time_h": total_time / 3600,
            "device": device,
            "seeds": SEEDS,
            "sigma_values": SIGMA_VALUES,
            "n_train_profiles": len(profiles),
            "regime_counts": regime_counts,
        },
        "baselines": {
            "spalding": eval_to_dict(spalding_eval),
            "spalding_holdout": spalding_holdout,
            "ap_dnwf_reference": {
                "rmse_mean": 2.962,
                "rmse_std": 0.008,
                "sign_accuracy": 0.910,
                "per_regime": {"R1": 1.47, "R2": 1.76, "R3": 2.19, "R4": 1.42, "R5": 3.07},
            },
        },
        "ablation": {},
        "logo_cv": logo_results,
    }

    # Aggregate ablation results by sigma
    for sigma in SIGMA_VALUES:
        sigma_runs = [r for r in all_ablation_results if r["sigma"] == sigma]
        rmses = [r["eval_train"]["overall_rmse"] for r in sigma_runs]
        signs = [r["eval_train"]["sign_accuracy"] for r in sigma_runs]

        per_regime_agg = {}
        for regime in regime_counts.keys():
            vals = [r["eval_train"]["per_regime"].get(regime, float("nan")) for r in sigma_runs]
            per_regime_agg[regime] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

        sign_per_regime_agg = {}
        for regime in regime_counts.keys():
            vals = [r["eval_train"]["sign_accuracy_per_regime"].get(regime, 0.0) for r in sigma_runs]
            sign_per_regime_agg[regime] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

        holdout_agg = {}
        for geo in holdout_dict.keys():
            vals = [r["holdout"].get(geo, {}).get("model_rmse", float("nan")) for r in sigma_runs]
            holdout_agg[geo] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

        compiled["ablation"][f"sigma_{sigma}"] = {
            "sigma": sigma,
            "n_seeds": len(sigma_runs),
            "rmse_mean": float(np.mean(rmses)),
            "rmse_std": float(np.std(rmses)),
            "sign_mean": float(np.mean(signs)),
            "sign_std": float(np.std(signs)),
            "per_regime": per_regime_agg,
            "sign_per_regime": sign_per_regime_agg,
            "holdout": holdout_agg,
            "individual_runs": [
                {
                    "seed": r["seed"],
                    "rmse": r["eval_train"]["overall_rmse"],
                    "sign": r["eval_train"]["sign_accuracy"],
                    "per_regime": r["eval_train"]["per_regime"],
                    "sign_per_regime": r["eval_train"]["sign_accuracy_per_regime"],
                }
                for r in sigma_runs
            ],
            "improvement_over_spalding": float(
                1.0 - np.mean(rmses) / max(spalding_eval.overall_rmse, 1e-10)
            ),
        }

    with open(RESULTS_DIR / "compiled_results.json", "w") as f:
        json.dump(compiled, f, indent=2)

    # --- Print final summary ---
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"\nSpalding baseline: RMSE={spalding_eval.overall_rmse:.4f}, sign={spalding_eval.sign_accuracy:.4f}")
    print(f"AP-DNWF reference: RMSE=2.962±0.008, sign=91.0%")
    print(f"\nGR-DNWF σ-ablation:")
    print(f"{'σ':>6s} | {'RMSE':>12s} | {'Sign':>12s} | {'Improvement':>12s}")
    print("-" * 50)
    for sigma in SIGMA_VALUES:
        s = compiled["ablation"][f"sigma_{sigma}"]
        print(f"{sigma:>6.1f} | {s['rmse_mean']:.4f}±{s['rmse_std']:.4f} | "
              f"{s['sign_mean']:.2%}±{s['sign_std']:.2%} | "
              f"{s['improvement_over_spalding']*100:.1f}%")

    print(f"\nLOGO Cross-Validation (σ=0.5):")
    print(f"{'Geometry':>20s} | {'GR-DNWF RMSE':>14s} | {'Spalding':>10s} | {'Sign':>10s}")
    print("-" * 65)
    for r in logo_results:
        print(f"{r['held_out_geometry']:>20s} | "
              f"{r['mean_rmse']:.4f}±{r['std_rmse']:.4f} | "
              f"{r['spalding_rmse']:.4f} | "
              f"{r['mean_sign']:.4f}±{r['std_sign']:.4f}")

    print(f"\nTotal time: {total_time:.1f}s ({total_time/3600:.2f}h)")
    print(f"Results saved to: {RESULTS_DIR / 'compiled_results.json'}")


def main():
    parser = argparse.ArgumentParser(description="GR-DNWF training (2-stage + ablation + LOGO)")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "ablation_only", "logo_only", "single"],
                        help="Training mode")
    parser.add_argument("--sigma", type=float, default=0.5, help="Sigma for single mode")
    parser.add_argument("--seed", type=int, default=0, help="Seed for single mode")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.mode == "full":
        run_full_training(device)
    elif args.mode == "single":
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        profiles = load_training_data(y_plus_max=300.0)
        holdout_dict = load_holdout_data(y_plus_max=300.0)
        holdout_flat = [p for ps in holdout_dict.values() for p in ps]
        run_2stage(
            seed=args.seed, sigma=args.sigma,
            profiles=profiles, holdout_flat=holdout_flat,
            holdout_dict=holdout_dict, device=device,
            out_dir=RESULTS_DIR / "single",
        )
    elif args.mode == "ablation_only":
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        profiles = load_training_data(y_plus_max=300.0)
        holdout_dict = load_holdout_data(y_plus_max=300.0)
        holdout_flat = [p for ps in holdout_dict.values() for p in ps]
        for sigma in SIGMA_VALUES:
            for seed in SEEDS:
                run_2stage(seed=seed, sigma=sigma, profiles=profiles,
                           holdout_flat=holdout_flat, holdout_dict=holdout_dict,
                           device=device, out_dir=RESULTS_DIR / "ablation")
    elif args.mode == "logo_only":
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        profiles = load_training_data(y_plus_max=300.0)
        for geo in LOGO_FOLDS:
            run_logo_fold(geo, profiles, sigma=0.5, seeds=SEEDS, device=device)


if __name__ == "__main__":
    main()
