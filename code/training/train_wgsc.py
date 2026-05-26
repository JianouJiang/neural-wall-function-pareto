"""WGSC fine-tuning: Wall-Gradient Sign Constraint on AP-DNWF stage2.

Loads pretrained AP-DNWF (sigmoid gate) and fine-tunes with WGSC hinge
loss to improve sign accuracy in R3-R5 regimes without sacrificing RMSE.

Architecture: FormulationDirectAP (ContinuousGeoEncoder + 3×64 FiLM-MLP,
              ~15K params, sigmoid gate α(β)).

WGSC loss: L_wgsc = λ · max(0, -s_true · f_θ(0))
  where s_true = sign(τ_w) and f_θ(0) is the network output at the wall.
  Only applied when |α| > 0.01 (i.e., gate is active in APG/separation).

Usage:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nohup python3 -u \
        -m codes.train_wgsc 2>&1 | tee codes/results/wgsc_training.log &
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from codes.neural_ode.data_loader import load_training_data, load_holdout_data
from codes.neural_ode.evaluation import (
    classify_regime,
    evaluate_formulation,
    evaluate_spalding,
    EvalResult,
)
from codes.neural_ode.formulations import FormulationDirectAP
from codes.neural_ode.training import (
    ProfileData,
    TrainConfig,
    train_direct,
    auto_device,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
AP_DIR = RESULTS_DIR / "ap_dnwf"


def eval_to_dict(er: EvalResult) -> dict:
    return {
        "overall_rmse": er.overall_rmse,
        "per_regime": er.per_regime,
        "sign_accuracy": er.sign_accuracy,
        "sign_accuracy_per_regime": er.sign_accuracy_per_regime,
        "n_profiles": len(er.per_profile),
    }


def load_ap_stage2(seed: int, device: str = "cpu") -> FormulationDirectAP:
    model = FormulationDirectAP(
        n_features=6, geo_dim=16, hidden_dim=64, n_layers=3,
        beta_0=1.0, k=5.0, beta_feature_idx=2, dropout=0.1, y_ref=0.0,
    )
    ckpt = AP_DIR / f"stage2_seed{seed}" / "model.pt"
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model = model.to(dtype=torch.float64, device=device)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 7])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wgsc_weight", type=float, default=5.0)
    parser.add_argument("--sign_loss_weight", type=float, default=2.0)
    parser.add_argument("--holdout_patience", type=int, default=40)
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    device = auto_device()

    out_dir = RESULTS_DIR / "wgsc_ap"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  WGSC Fine-Tuning: AP-DNWF stage2 → AP-DNWF+WGSC")
    print(f"  Device: {device}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Epochs: {args.epochs}, LR: {args.lr}")
    print(f"  wgsc_weight: {args.wgsc_weight}, sign_loss_weight: {args.sign_loss_weight}")
    print("=" * 72)

    print("\nLoading training data...")
    train_profiles = load_training_data(y_plus_max=300.0)
    holdout_data = load_holdout_data()
    all_holdout = [p for ps in holdout_data.values() for p in ps]

    regime_counts: dict[str, int] = {}
    for p in train_profiles:
        r = classify_regime(p)
        regime_counts[r] = regime_counts.get(r, 0) + 1
    print(f"  {len(train_profiles)} profiles, regimes: {dict(sorted(regime_counts.items()))}")

    n_holdout_es = min(100, len(train_profiles) // 7)
    rng = np.random.default_rng(0)
    indices = rng.choice(len(train_profiles), size=n_holdout_es, replace=False)
    holdout_es = [train_profiles[i] for i in sorted(indices)]

    print("\nBaseline AP-DNWF (pre-WGSC) evaluation...")
    baseline_ap = {}
    for seed in args.seeds:
        model = load_ap_stage2(seed, device)
        model.eval()
        ev = evaluate_formulation(model, train_profiles, device=device)
        baseline_ap[seed] = eval_to_dict(ev)
        print(f"  seed={seed}: RMSE={ev.overall_rmse:.4f}, Sign={ev.sign_accuracy:.4f}")

    config = TrainConfig(
        lr=args.lr,
        epochs=args.epochs,
        scheduler_T_max=args.epochs,
        device=device,
        yplus_augment=True,
        yplus_match_values=[30.0, 50.0, 100.0, 150.0, 300.0],
        sign_loss_weight=args.sign_loss_weight,
        wgsc_weight=args.wgsc_weight,
        geometry_balance=True,
        holdout_patience=args.holdout_patience,
        print_every=10,
        warmup_epochs=3,
        warmup_lr=3e-5,
        max_grad_norm=1.0,
        weight_decay=0.0,
        train_grid=30,
    )

    all_runs = []
    for seed in args.seeds:
        print(f"\n{'='*72}")
        print(f"  WGSC fine-tune seed={seed}")
        print(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*72}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        model = load_ap_stage2(seed, device)
        model.train()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Loaded AP-DNWF stage2 seed={seed}, {n_params:,} params")

        result = train_direct(model, train_profiles, config, holdout_profiles=holdout_es)

        model_path = out_dir / f"WGSC_seed{seed}_model.pt"
        torch.save(model.state_dict(), model_path)
        print(f"  Saved: {model_path}")

        model.eval()
        train_ev = evaluate_formulation(model, train_profiles, device=device)
        print(f"\n  Post-WGSC train: RMSE={train_ev.overall_rmse:.4f}, "
              f"Sign={train_ev.sign_accuracy:.4f}")
        print(f"  Per-regime RMSE: {train_ev.per_regime}")
        print(f"  Per-regime sign: {train_ev.sign_accuracy_per_regime}")

        holdout_ev = {}
        for geo_key, profiles in holdout_data.items():
            he = evaluate_formulation(model, profiles, device=device)
            holdout_ev[geo_key] = eval_to_dict(he)
            print(f"  Holdout [{geo_key}]: RMSE={he.overall_rmse:.4f}, Sign={he.sign_accuracy:.4f}")

        pre = baseline_ap[seed]
        rmse_delta = train_ev.overall_rmse - pre["overall_rmse"]
        sign_delta = train_ev.sign_accuracy - pre["sign_accuracy"]
        print(f"\n  Delta vs pre-WGSC: RMSE {rmse_delta:+.4f}, Sign {sign_delta:+.4f}")

        run_info = {
            "seed": seed,
            "n_params": n_params,
            "train_time_s": result.elapsed_s,
            "best_epoch": result.best_epoch,
            "final_loss": result.final_loss,
            "pre_wgsc": pre,
            "post_wgsc_train": eval_to_dict(train_ev),
            "post_wgsc_holdout": holdout_ev,
            "rmse_delta": rmse_delta,
            "sign_delta": sign_delta,
            "loss_last20": result.loss_history[-20:],
            "holdout_last20": result.holdout_loss_history[-20:],
        }
        all_runs.append(run_info)

    pre_rmses = [baseline_ap[s]["overall_rmse"] for s in args.seeds]
    pre_signs = [baseline_ap[s]["sign_accuracy"] for s in args.seeds]
    post_rmses = [r["post_wgsc_train"]["overall_rmse"] for r in all_runs]
    post_signs = [r["post_wgsc_train"]["sign_accuracy"] for r in all_runs]

    print("\n" + "=" * 72)
    print("  WGSC FINE-TUNING SUMMARY")
    print("=" * 72)
    print(f"  {'':>20} {'RMSE':>16} {'Sign%':>16}")
    print(f"  {'Pre-WGSC (AP)':<20} {np.mean(pre_rmses):>6.4f} ± {np.std(pre_rmses):.4f}  "
          f"{np.mean(pre_signs)*100:>6.1f} ± {np.std(pre_signs)*100:.1f}%")
    print(f"  {'Post-WGSC (AP+W)':<20} {np.mean(post_rmses):>6.4f} ± {np.std(post_rmses):.4f}  "
          f"{np.mean(post_signs)*100:>6.1f} ± {np.std(post_signs)*100:.1f}%")
    print(f"  {'Delta':<20} {np.mean(post_rmses)-np.mean(pre_rmses):>+6.4f}              "
          f"{(np.mean(post_signs)-np.mean(pre_signs))*100:>+6.1f}pp")

    output = {
        "config": {
            "seeds": args.seeds,
            "epochs": args.epochs,
            "lr": args.lr,
            "wgsc_weight": args.wgsc_weight,
            "sign_loss_weight": args.sign_loss_weight,
            "holdout_patience": args.holdout_patience,
            "n_train": len(train_profiles),
            "regime_counts": regime_counts,
        },
        "baseline_ap": baseline_ap,
        "summary": {
            "pre_rmse_mean": float(np.mean(pre_rmses)),
            "pre_rmse_std": float(np.std(pre_rmses)),
            "pre_sign_mean": float(np.mean(pre_signs)),
            "pre_sign_std": float(np.std(pre_signs)),
            "post_rmse_mean": float(np.mean(post_rmses)),
            "post_rmse_std": float(np.std(post_rmses)),
            "post_sign_mean": float(np.mean(post_signs)),
            "post_sign_std": float(np.std(post_signs)),
        },
        "runs": all_runs,
    }
    with open(out_dir / "wgsc_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Results saved to {out_dir / 'wgsc_results.json'}")
    print(f"  Models saved to {out_dir}/WGSC_seed*_model.pt")
    print(f"\n  Completed: {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
