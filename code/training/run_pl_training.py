"""L2 Training: PL-DNWF ablation study (Node 005).

5 configurations × 5 seeds:
  C0: PL-DNWF 8D + RBGA  (proposed method)
  C1: PL-DNWF 6D + RBGA  (ablation: base features only)
  C2: PL-DNWF 8D uniform (ablation: no RBGA)
  C3: AP-DNWF 6D + FiLM  (iter11 baseline retrained on HRCE)
  C4: Spalding            (classical baseline, no training)

Usage:
    nohup python3 -u -m codes.run_pl_training --epochs 200 --seeds 42 123 7 2024 314 \
        2>&1 | tee codes/results/pl_node005.log &
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from codes.neural_ode.data_loader import (
    load_training_data,
    load_holdout_data,
    N_FEATURES,
    N_FEATURES_AUG,
)
from codes.neural_ode.evaluation import (
    classify_regime,
    evaluate_formulation,
    evaluate_spalding,
    evaluate_classical,
    spalding_U_plus,
    reichardt_U_plus,
    werner_wengle_U_plus,
    compute_regime_balanced_weights,
    EvalResult,
)
from codes.neural_ode.formulations import FormulationPL, FormulationDirect
from codes.neural_ode.training import (
    ProfileData,
    TrainConfig,
    TrainResult,
    auto_device,
    train_direct,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
NODE_DIR = Path(__file__).resolve().parent.parent / "development" / "nodes" / "node_005"


def eval_to_dict(er: EvalResult) -> dict:
    return {
        "overall_rmse": er.overall_rmse,
        "per_regime": er.per_regime,
        "sign_accuracy": er.sign_accuracy,
        "sign_accuracy_per_regime": er.sign_accuracy_per_regime,
        "n_profiles": len(er.per_profile),
    }


def regime_summary(profiles: list[ProfileData]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for p in profiles:
        r = classify_regime(p)
        counts[r] = counts.get(r, 0) + 1
    return dict(sorted(counts.items()))


def extract_alpha_profile_pl(
    formulation: FormulationPL,
    profiles: list[ProfileData],
    device: str = "cpu",
) -> dict[str, dict]:
    from codes.neural_ode.scaling import (
        duprat_mixed_scale, pressure_velocity,
    )
    formulation = formulation.to(dtype=torch.float64, device=device)
    formulation.eval()

    regime_alpha: dict[str, list[float]] = {}
    with torch.no_grad():
        for profile in profiles:
            features = profile.features.to(device=device, dtype=torch.float64).unsqueeze(0)
            formulation.set_features(features)
            alpha = formulation.get_alpha().item()
            regime = classify_regime(profile)
            regime_alpha.setdefault(regime, []).append(alpha)

    summary = {}
    for regime, vals in regime_alpha.items():
        summary[regime] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary


def run_pl(
    seed: int,
    train_profiles: list[ProfileData],
    holdout_for_es: list[ProfileData],
    holdout_data: dict[str, list[ProfileData]],
    out_dir: Path,
    config: TrainConfig,
    n_features: int,
    hidden_dim: int,
    n_blocks: int,
    device: str,
    config_name: str,
) -> dict:
    run_tag = f"{config_name}_seed{seed}"
    print(f"\n{'='*70}")
    print(f"  {run_tag}  (started {time.strftime('%H:%M:%S')})")
    print(f"{'='*70}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    formulation = FormulationPL(
        n_features=n_features,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        beta_c=0.5,
        beta_sat=5.0,
        beta_feature_idx=2,
    )
    n_params = sum(p.numel() for p in formulation.parameters())
    print(f"  Parameters: {n_params}")

    t0 = time.time()
    train_result = train_direct(
        formulation, train_profiles, config,
        holdout_profiles=holdout_for_es,
    )
    train_time = time.time() - t0

    print(f"\n{run_tag} training: {train_time:.1f}s ({train_time/60:.1f}min), "
          f"final_loss={train_result.final_loss:.6e}, "
          f"best_epoch={train_result.best_epoch}, "
          f"best_holdout={train_result.best_holdout_loss:.6e}")

    model_path = out_dir / f"{run_tag}_model.pt"
    torch.save(formulation.state_dict(), model_path)
    print(f"  Saved model: {model_path}")

    print(f"  Evaluating on training data...")
    eval_train = evaluate_formulation(formulation, train_profiles, device=device)
    print(f"  Train RMSE: {eval_train.overall_rmse:.4f}, "
          f"regimes: {eval_train.per_regime}, "
          f"sign: {eval_train.sign_accuracy:.2%}")

    holdout_results: dict[str, dict] = {}
    for geo, profiles in holdout_data.items():
        if not profiles:
            continue
        er = evaluate_formulation(formulation, profiles, device=device)
        holdout_results[geo] = eval_to_dict(er)
        print(f"  Holdout {geo}: RMSE={er.overall_rmse:.4f}, sign={er.sign_accuracy:.2%}")

    alpha_info = extract_alpha_profile_pl(formulation, train_profiles, device=device)
    print(f"  Alpha profile: {alpha_info}")

    return {
        "config": config_name,
        "seed": seed,
        "n_features": n_features,
        "n_params": n_params,
        "train_time_s": train_time,
        "final_loss": train_result.final_loss,
        "best_epoch": train_result.best_epoch,
        "best_holdout_loss": train_result.best_holdout_loss,
        "loss_history": train_result.loss_history,
        "holdout_loss_history": train_result.holdout_loss_history,
        "train_eval": eval_to_dict(eval_train),
        "holdout_eval": holdout_results,
        "alpha_info": alpha_info,
    }


def run_apdnwf(
    seed: int,
    train_profiles: list[ProfileData],
    holdout_for_es: list[ProfileData],
    holdout_data: dict[str, list[ProfileData]],
    out_dir: Path,
    config: TrainConfig,
    hidden_dim: int,
    n_layers: int,
    device: str,
) -> dict:
    run_tag = f"C3_APDNWF_seed{seed}"
    print(f"\n{'='*70}")
    print(f"  {run_tag}  (started {time.strftime('%H:%M:%S')})")
    print(f"{'='*70}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    formulation = FormulationDirect(
        n_features=N_FEATURES,
        geo_dim=4,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        beta_0=1.0,
        k=3.0,
    )
    n_params = sum(p.numel() for p in formulation.parameters())
    print(f"  Parameters: {n_params}")

    t0 = time.time()
    train_result = train_direct(
        formulation, train_profiles, config,
        holdout_profiles=holdout_for_es,
    )
    train_time = time.time() - t0

    print(f"\n{run_tag} training: {train_time:.1f}s ({train_time/60:.1f}min), "
          f"final_loss={train_result.final_loss:.6e}, "
          f"best_epoch={train_result.best_epoch}, "
          f"best_holdout={train_result.best_holdout_loss:.6e}")

    model_path = out_dir / f"{run_tag}_model.pt"
    torch.save(formulation.state_dict(), model_path)
    print(f"  Saved model: {model_path}")

    print(f"  Evaluating on training data...")
    eval_train = evaluate_formulation(formulation, train_profiles, device=device)
    print(f"  Train RMSE: {eval_train.overall_rmse:.4f}, "
          f"regimes: {eval_train.per_regime}, "
          f"sign: {eval_train.sign_accuracy:.2%}")

    holdout_results: dict[str, dict] = {}
    for geo, profiles in holdout_data.items():
        if not profiles:
            continue
        er = evaluate_formulation(formulation, profiles, device=device)
        holdout_results[geo] = eval_to_dict(er)
        print(f"  Holdout {geo}: RMSE={er.overall_rmse:.4f}, sign={er.sign_accuracy:.2%}")

    return {
        "config": "C3_APDNWF",
        "seed": seed,
        "n_features": N_FEATURES,
        "n_params": n_params,
        "train_time_s": train_time,
        "final_loss": train_result.final_loss,
        "best_epoch": train_result.best_epoch,
        "best_holdout_loss": train_result.best_holdout_loss,
        "loss_history": train_result.loss_history,
        "holdout_loss_history": train_result.holdout_loss_history,
        "train_eval": eval_to_dict(eval_train),
        "holdout_eval": holdout_results,
    }


def compile_results(
    all_results: list[dict],
    spalding_train: EvalResult,
    spalding_holdout: dict[str, dict],
    regime_counts: dict[str, int],
    n_train: int,
    args,
) -> dict:
    configs = {}
    for r in all_results:
        cname = r["config"]
        if cname not in configs:
            configs[cname] = []
        configs[cname].append(r)

    summary = {}
    for cname, runs in configs.items():
        rmses = [r["train_eval"]["overall_rmse"] for r in runs]
        signs = [r["train_eval"]["sign_accuracy"] for r in runs]
        holdout_rmses = []
        for r in runs:
            h_rmses = [v["overall_rmse"] for v in r["holdout_eval"].values()]
            if h_rmses:
                holdout_rmses.append(float(np.mean(h_rmses)))

        per_regime_means = {}
        all_regimes = set()
        for r in runs:
            all_regimes.update(r["train_eval"]["per_regime"].keys())
        for regime in sorted(all_regimes):
            vals = [r["train_eval"]["per_regime"].get(regime, float("nan")) for r in runs]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                per_regime_means[regime] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }

        sign_per_regime_means = {}
        for regime in sorted(all_regimes):
            vals = [r["train_eval"]["sign_accuracy_per_regime"].get(regime, float("nan")) for r in runs]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                sign_per_regime_means[regime] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }

        summary[cname] = {
            "n_seeds": len(runs),
            "n_params": runs[0].get("n_params", 0),
            "n_features": runs[0].get("n_features", 0),
            "train_rmse_mean": float(np.mean(rmses)),
            "train_rmse_std": float(np.std(rmses)),
            "sign_accuracy_mean": float(np.mean(signs)),
            "sign_accuracy_std": float(np.std(signs)),
            "per_regime_rmse": per_regime_means,
            "sign_per_regime": sign_per_regime_means,
            "holdout_rmse_mean": float(np.mean(holdout_rmses)) if holdout_rmses else None,
            "holdout_rmse_std": float(np.std(holdout_rmses)) if holdout_rmses else None,
            "best_epochs": [r["best_epoch"] for r in runs],
            "train_times_s": [r["train_time_s"] for r in runs],
        }

    spalding_dict = eval_to_dict(spalding_train)
    improvement = {}
    sp_rmse = spalding_dict["overall_rmse"]
    for cname, s in summary.items():
        imp = (sp_rmse - s["train_rmse_mean"]) / sp_rmse * 100
        improvement[cname] = round(imp, 2)

    return {
        "experiment": "PL-DNWF_ablation_node005",
        "n_train_profiles": n_train,
        "regime_counts": regime_counts,
        "config": {
            "epochs": args.epochs,
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
            "seeds": args.seeds,
        },
        "baselines": {
            "spalding_train": spalding_dict,
            "spalding_holdout": spalding_holdout,
        },
        "summary": summary,
        "improvement_over_spalding_pct": improvement,
        "runs": [{k: v for k, v in r.items()
                  if k not in ("loss_history", "holdout_loss_history")}
                 for r in all_results],
    }


def main():
    parser = argparse.ArgumentParser(description="PL-DNWF ablation (Node 005)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7, 2024, 314])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_blocks", type=int, default=3)
    parser.add_argument("--holdout_patience", type=int, default=30)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--configs", type=str, nargs="+",
                        default=["C0", "C1", "C2", "C3"],
                        choices=["C0", "C1", "C2", "C3"])
    args = parser.parse_args()

    device = args.device or auto_device()
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"\n{'='*70}")
    print(f"PL-DNWF ABLATION STUDY — NODE 005")
    print(f"{'='*70}")

    print(f"\nLoading training data (HRCE, augmented 8D features)...")
    train_profiles_8d = load_training_data(
        augmented_features=True, use_hrce=True,
    )
    regime_counts = regime_summary(train_profiles_8d)
    n_train = len(train_profiles_8d)
    print(f"  Train (8D): {n_train} profiles")
    print(f"  Regimes: {regime_counts}")

    train_profiles_6d = None
    if "C1" in args.configs or "C3" in args.configs:
        print(f"\nLoading training data (HRCE, base 6D features)...")
        train_profiles_6d = load_training_data(
            augmented_features=False, use_hrce=True,
        )
        print(f"  Train (6D): {len(train_profiles_6d)} profiles")

    print("\nLoading holdout data (8D)...")
    holdout_data_8d = load_holdout_data(augmented_features=True, use_hrce=True)
    holdout_flat_8d = [p for ps in holdout_data_8d.values() for p in ps]
    print(f"  Total holdout (8D): {len(holdout_flat_8d)}")
    for geo, profiles in holdout_data_8d.items():
        print(f"    {geo}: {len(profiles)} profiles")

    holdout_data_6d = None
    if "C1" in args.configs or "C3" in args.configs:
        print("\nLoading holdout data (6D)...")
        holdout_data_6d = load_holdout_data(augmented_features=False, use_hrce=True)
        holdout_flat_6d = [p for ps in holdout_data_6d.values() for p in ps]
        print(f"  Total holdout (6D): {len(holdout_flat_6d)}")

    max_holdout_es = 100
    rng_es = np.random.RandomState(0)
    if len(holdout_flat_8d) > max_holdout_es:
        indices = rng_es.choice(len(holdout_flat_8d), max_holdout_es, replace=False)
        holdout_es_8d = [holdout_flat_8d[i] for i in sorted(indices)]
    else:
        holdout_es_8d = holdout_flat_8d
    print(f"  Early-stopping holdout (8D): {len(holdout_es_8d)} profiles")

    holdout_es_6d = None
    if holdout_data_6d is not None:
        holdout_flat_6d_list = [p for ps in holdout_data_6d.values() for p in ps]
        if len(holdout_flat_6d_list) > max_holdout_es:
            indices = rng_es.choice(len(holdout_flat_6d_list), max_holdout_es, replace=False)
            holdout_es_6d = [holdout_flat_6d_list[i] for i in sorted(indices)]
        else:
            holdout_es_6d = holdout_flat_6d_list
        print(f"  Early-stopping holdout (6D): {len(holdout_es_6d)} profiles")

    rbga_weights = compute_regime_balanced_weights(train_profiles_8d)
    print(f"\nRBGA weights: {rbga_weights}")

    print(f"\nEvaluating Spalding baseline...")
    spalding_train = evaluate_spalding(train_profiles_8d, device=device)
    print(f"  Spalding train RMSE: {spalding_train.overall_rmse:.4f}, "
          f"sign: {spalding_train.sign_accuracy:.2%}")
    print(f"  Per-regime: {spalding_train.per_regime}")

    spalding_holdout: dict[str, dict] = {}
    for geo, profiles in holdout_data_8d.items():
        sr = evaluate_spalding(profiles, device=device)
        spalding_holdout[geo] = eval_to_dict(sr)
        print(f"  Spalding {geo}: RMSE={sr.overall_rmse:.4f}")

    out_dir = RESULTS_DIR / "pl_node005"
    out_dir.mkdir(parents=True, exist_ok=True)
    NODE_DIR.mkdir(parents=True, exist_ok=True)

    base_config_rbga = TrainConfig(
        lr=args.lr,
        epochs=args.epochs,
        scheduler_T_max=args.epochs,
        print_every=max(1, args.epochs // 20),
        device=device,
        yplus_augment=True,
        yplus_match_values=[30.0, 50.0, 100.0, 150.0, 300.0],
        regime_weights=rbga_weights,
        max_grad_norm=1.0,
        warmup_epochs=5,
        warmup_lr=1e-4,
        train_grid=20,
        sign_loss_weight=1.0,
        geometry_balance=True,
        holdout_patience=args.holdout_patience,
        weight_decay=1e-5,
    )

    base_config_uniform = TrainConfig(
        lr=args.lr,
        epochs=args.epochs,
        scheduler_T_max=args.epochs,
        print_every=max(1, args.epochs // 20),
        device=device,
        yplus_augment=True,
        yplus_match_values=[30.0, 50.0, 100.0, 150.0, 300.0],
        regime_weights=None,
        max_grad_norm=1.0,
        warmup_epochs=5,
        warmup_lr=1e-4,
        train_grid=20,
        sign_loss_weight=1.0,
        geometry_balance=True,
        holdout_patience=args.holdout_patience,
        weight_decay=1e-5,
    )

    base_config_apdnwf = TrainConfig(
        lr=args.lr,
        epochs=args.epochs,
        scheduler_T_max=args.epochs,
        print_every=max(1, args.epochs // 20),
        device=device,
        yplus_augment=True,
        yplus_match_values=[30.0, 50.0, 100.0, 150.0, 300.0],
        regime_weights=rbga_weights,
        max_grad_norm=1.0,
        warmup_epochs=5,
        warmup_lr=1e-4,
        train_grid=20,
        sign_loss_weight=1.0,
        geometry_balance=True,
        holdout_patience=args.holdout_patience,
        weight_decay=1e-5,
    )

    seeds = args.seeds
    configs_to_run = args.configs

    n_runs = sum(len(seeds) for c in configs_to_run if c != "C4")
    print(f"\n{'='*70}")
    print(f"ABLATION PLAN: {len(configs_to_run)} configs × {len(seeds)} seeds = {n_runs} runs")
    print(f"  C0: PL-DNWF 8D + RBGA (proposed)")
    print(f"  C1: PL-DNWF 6D + RBGA (feature ablation)")
    print(f"  C2: PL-DNWF 8D uniform (RBGA ablation)")
    print(f"  C3: AP-DNWF 6D + FiLM (iter11 baseline)")
    print(f"  C4: Spalding (classical, no training)")
    print(f"  Epochs: {args.epochs}, LR: {args.lr}")
    print(f"  Seeds: {seeds}")
    print(f"  Output: {out_dir}")
    print(f"{'='*70}\n")

    t_global = time.time()
    all_results: list[dict] = []
    completed = 0

    for config_name in configs_to_run:
        for seed in seeds:
            completed += 1
            print(f"\n>>> Run {completed}/{n_runs}: {config_name} seed={seed}")

            if config_name == "C0":
                result = run_pl(
                    seed, train_profiles_8d, holdout_es_8d,
                    holdout_data_8d, out_dir, base_config_rbga,
                    n_features=N_FEATURES_AUG, hidden_dim=args.hidden_dim,
                    n_blocks=args.n_blocks, device=device,
                    config_name="C0_PL8D_RBGA",
                )
            elif config_name == "C1":
                result = run_pl(
                    seed, train_profiles_6d, holdout_es_6d,
                    holdout_data_6d, out_dir, base_config_rbga,
                    n_features=N_FEATURES, hidden_dim=args.hidden_dim,
                    n_blocks=args.n_blocks, device=device,
                    config_name="C1_PL6D_RBGA",
                )
            elif config_name == "C2":
                result = run_pl(
                    seed, train_profiles_8d, holdout_es_8d,
                    holdout_data_8d, out_dir, base_config_uniform,
                    n_features=N_FEATURES_AUG, hidden_dim=args.hidden_dim,
                    n_blocks=args.n_blocks, device=device,
                    config_name="C2_PL8D_uniform",
                )
            elif config_name == "C3":
                result = run_apdnwf(
                    seed, train_profiles_6d, holdout_es_6d,
                    holdout_data_6d, out_dir, base_config_apdnwf,
                    hidden_dim=args.hidden_dim, n_layers=args.n_blocks,
                    device=device,
                )
            else:
                continue

            all_results.append(result)

            elapsed = time.time() - t_global
            per_run = elapsed / completed
            remaining = per_run * (n_runs - completed)
            print(f"\n  Progress: {completed}/{n_runs}, "
                  f"elapsed={elapsed/60:.1f}min, ETA={remaining/60:.1f}min")

            partial = compile_results(
                all_results, spalding_train, spalding_holdout,
                regime_counts, n_train, args,
            )
            with open(out_dir / "results_partial.json", "w") as f:
                json.dump(partial, f, indent=2, default=str)

    total_time = time.time() - t_global

    final = compile_results(
        all_results, spalding_train, spalding_holdout,
        regime_counts, n_train, args,
    )
    with open(out_dir / "results.json", "w") as f:
        json.dump(final, f, indent=2, default=str)

    node_results = {k: v for k, v in final.items()}
    with open(NODE_DIR / "results.json", "w") as f:
        json.dump(node_results, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"PL-DNWF ABLATION SUMMARY")
    print(f"{'='*70}")

    sp_rmse = spalding_train.overall_rmse
    print(f"\nSpalding baseline: RMSE={sp_rmse:.4f}, sign={spalding_train.sign_accuracy:.2%}")

    for cname, s in final["summary"].items():
        imp = final["improvement_over_spalding_pct"].get(cname, 0)
        print(f"\n{cname}:")
        print(f"  RMSE: {s['train_rmse_mean']:.4f} ± {s['train_rmse_std']:.4f} "
              f"({imp:+.1f}% vs Spalding)")
        print(f"  Sign: {s['sign_accuracy_mean']:.2%} ± {s['sign_accuracy_std']:.2%}")
        if s["holdout_rmse_mean"] is not None:
            print(f"  Holdout RMSE: {s['holdout_rmse_mean']:.4f} ± {s['holdout_rmse_std']:.4f}")
        print(f"  Per-regime RMSE: ", end="")
        for r, v in sorted(s["per_regime_rmse"].items()):
            print(f"{r}={v['mean']:.3f}±{v['std']:.3f}  ", end="")
        print()

    print(f"\nResults saved to:")
    print(f"  {out_dir / 'results.json'}")
    print(f"  {NODE_DIR / 'results.json'}")
    print(f"Total time: {total_time:.1f}s ({total_time/3600:.2f}h)")


if __name__ == "__main__":
    main()
