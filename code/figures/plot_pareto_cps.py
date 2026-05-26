"""Generate Pareto frontier and CPS comparison figures for Node 007.

Reads cps_evaluation.json and (optionally) wgsc_results.json to produce:
  1. Pareto frontier plot (RMSE vs Sign accuracy)
  2. Per-regime RMSE comparison bar chart
  3. Per-regime sign accuracy comparison
  4. Threshold sweep curve

Usage:
    python3 codes/plot_pareto_cps.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("codes/results")
NODE_DIR = Path("development/nodes/node_007")
FIG_DIR = NODE_DIR / "figures"


def load_json(path: Path) -> dict | None:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def plot_pareto_frontier(cps_data: dict, wgsc_data: dict | None):
    """Plot RMSE vs Sign accuracy for AP, ER, CPS, and optionally WGSC."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    summary = cps_data["multi_seed_summary"]
    methods = []

    ap = summary["ap"]
    er = summary["er"]
    cps = summary["cps"]

    ax.errorbar(ap["sign_mean"] * 100, ap["rmse_mean"],
                xerr=ap["sign_std"] * 100, yerr=ap["rmse_std"],
                fmt="o", markersize=10, color="#1f77b4", capsize=4, linewidth=2,
                label=f'AP-DNWF (RMSE={ap["rmse_mean"]:.2f})')
    ax.errorbar(er["sign_mean"] * 100, er["rmse_mean"],
                xerr=er["sign_std"] * 100, yerr=er["rmse_std"],
                fmt="s", markersize=10, color="#ff7f0e", capsize=4, linewidth=2,
                label=f'ER-DNWF (RMSE={er["rmse_mean"]:.2f})')
    ax.errorbar(cps["sign_mean"] * 100, cps["rmse_mean"],
                xerr=cps["sign_std"] * 100, yerr=cps["rmse_std"],
                fmt="^", markersize=12, color="#2ca02c", capsize=4, linewidth=2,
                label=f'CPS (RMSE={cps["rmse_mean"]:.2f})')

    if wgsc_data:
        ws = wgsc_data["summary"]
        ax.errorbar(ws["post_sign_mean"] * 100, ws["post_rmse_mean"],
                    xerr=ws["post_sign_std"] * 100, yerr=ws["post_rmse_std"],
                    fmt="D", markersize=10, color="#d62728", capsize=4, linewidth=2,
                    label=f'AP+WGSC (RMSE={ws["post_rmse_mean"]:.2f})')

    spalding_rmse = 16.98
    ax.axhline(spalding_rmse, color="gray", linestyle="--", alpha=0.5, label="Spalding")

    ax.set_xlabel("Sign Accuracy (%)", fontsize=13)
    ax.set_ylabel("Overall RMSE", fontsize=13)
    ax.set_title("Pareto Frontier: RMSE vs Sign Accuracy", fontsize=14)
    ax.legend(fontsize=10, loc="upper left")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(85, 100)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "pareto_frontier.pdf", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "pareto_frontier.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved pareto_frontier.{{pdf,png}}")


def plot_regime_comparison(cps_data: dict, wgsc_data: dict | None):
    """Per-regime RMSE bar chart."""
    seed0 = cps_data["per_seed"][0]
    ap = seed0["ap_train"]
    er = seed0["er_train"]
    cps = seed0["cps_train"]

    regimes = sorted(set(ap["per_regime"].keys()) |
                     set(er["per_regime"].keys()) |
                     set(cps["per_regime"].keys()))

    x = np.arange(len(regimes))
    width = 0.2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # RMSE comparison
    ap_vals = [ap["per_regime"].get(r, 0) for r in regimes]
    er_vals = [er["per_regime"].get(r, 0) for r in regimes]
    cps_vals = [cps["per_regime"].get(r, 0) for r in regimes]

    bars = [
        ax1.bar(x - width, ap_vals, width, label="AP-DNWF", color="#1f77b4", alpha=0.8),
        ax1.bar(x, er_vals, width, label="ER-DNWF", color="#ff7f0e", alpha=0.8),
        ax1.bar(x + width, cps_vals, width, label="CPS", color="#2ca02c", alpha=0.8),
    ]

    if wgsc_data and wgsc_data["runs"]:
        wgsc_train = wgsc_data["runs"][0]["post_wgsc_train"]
        wgsc_vals = [wgsc_train["per_regime"].get(r, 0) for r in regimes]
        bars.append(ax1.bar(x + 2 * width, wgsc_vals, width, label="AP+WGSC", color="#d62728", alpha=0.8))

    ax1.set_xlabel("Regime", fontsize=12)
    ax1.set_ylabel("Mean Profile RMSE", fontsize=12)
    ax1.set_title("Per-Regime RMSE Comparison", fontsize=13)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes)
    ax1.legend(fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    # Sign accuracy comparison (R3-R5 only)
    sign_regimes = [r for r in regimes if r in ("R3", "R4", "R5")]
    if sign_regimes:
        x2 = np.arange(len(sign_regimes))
        ap_sign = [ap.get("sign_per_regime", {}).get(r, 0) * 100 for r in sign_regimes]
        er_sign = [er.get("sign_per_regime", {}).get(r, 0) * 100 for r in sign_regimes]
        cps_sign = [cps.get("sign_per_regime", {}).get(r, 0) * 100 for r in sign_regimes]

        ax2.bar(x2 - width, ap_sign, width, label="AP-DNWF", color="#1f77b4", alpha=0.8)
        ax2.bar(x2, er_sign, width, label="ER-DNWF", color="#ff7f0e", alpha=0.8)
        ax2.bar(x2 + width, cps_sign, width, label="CPS", color="#2ca02c", alpha=0.8)

        if wgsc_data and wgsc_data["runs"]:
            wgsc_sign = [wgsc_train.get("sign_accuracy_per_regime", {}).get(r, 0) * 100 for r in sign_regimes]
            ax2.bar(x2 + 2 * width, wgsc_sign, width, label="AP+WGSC", color="#d62728", alpha=0.8)

        ax2.set_xlabel("Regime", fontsize=12)
        ax2.set_ylabel("Sign Accuracy (%)", fontsize=12)
        ax2.set_title("Per-Regime Sign Accuracy (R3-R5)", fontsize=13)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(sign_regimes)
        ax2.legend(fontsize=9)
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.set_ylim(0, 105)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "regime_comparison.pdf", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "regime_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved regime_comparison.{{pdf,png}}")


def plot_threshold_sweep(cps_data: dict):
    """Plot CPS performance vs alpha threshold."""
    seed0 = cps_data["per_seed"][0]
    sweep = seed0["threshold_search"]

    thresholds = [s["threshold"] for s in sweep]
    rmses = [s["rmse"] for s in sweep]
    signs = [s["sign"] * 100 for s in sweep]
    n_ap = [s["n_from_ap"] for s in sweep]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    l1, = ax1.plot(thresholds, rmses, "b-o", markersize=4, linewidth=2, label="RMSE")
    l2, = ax2.plot(thresholds, signs, "r-s", markersize=4, linewidth=2, label="Sign %")

    best_thresh = seed0["best_threshold"]
    ax1.axvline(best_thresh, color="green", linestyle="--", alpha=0.7,
                label=f"Best α={best_thresh:.2f}")

    ax1.set_xlabel("CPS Threshold (α_thresh)", fontsize=13)
    ax1.set_ylabel("Overall RMSE", fontsize=13, color="blue")
    ax2.set_ylabel("Sign Accuracy (%)", fontsize=13, color="red")
    ax1.tick_params(axis="y", labelcolor="blue")
    ax2.tick_params(axis="y", labelcolor="red")

    lines = [l1, l2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, fontsize=10, loc="center left")

    ax1.set_title("CPS Threshold Sweep", fontsize=14)
    ax1.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_sweep.pdf", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "threshold_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved threshold_sweep.{{pdf,png}}")


def plot_holdout_comparison(cps_data: dict):
    """Holdout results comparison."""
    seed0 = cps_data["per_seed"][0]
    holdout_cps = seed0["holdout_cps"]
    holdout_ap = seed0["holdout_ap"]
    holdout_er = seed0["holdout_er"]

    if not holdout_cps:
        print("  No holdout data, skipping holdout plot.")
        return

    geo_keys = sorted(holdout_cps.keys())
    x = np.arange(len(geo_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))

    ap_rmse = [holdout_ap[k]["rmse"] for k in geo_keys]
    er_rmse = [holdout_er[k]["rmse"] for k in geo_keys]
    cps_rmse = [holdout_cps[k]["rmse"] for k in geo_keys]

    ax.bar(x - width, ap_rmse, width, label="AP-DNWF", color="#1f77b4", alpha=0.8)
    ax.bar(x, er_rmse, width, label="ER-DNWF", color="#ff7f0e", alpha=0.8)
    ax.bar(x + width, cps_rmse, width, label="CPS", color="#2ca02c", alpha=0.8)

    ax.set_xlabel("Holdout Geometry", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Holdout Generalization (OOD)", fontsize=13)
    ax.set_xticks(x)
    labels = [k.replace("_", "\n") for k in geo_keys]
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "holdout_comparison.pdf", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "holdout_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved holdout_comparison.{{pdf,png}}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading results...")

    cps_data = load_json(RESULTS / "cps_evaluation.json")
    wgsc_data = load_json(RESULTS / "wgsc_ap" / "wgsc_results.json")

    if cps_data is None:
        print("  ERROR: cps_evaluation.json not found. Run eval_cps.py first.")
        return

    if wgsc_data:
        print("  Found WGSC results — including in plots.")
    else:
        print("  No WGSC results yet — plotting AP/ER/CPS only.")

    print("\nGenerating figures...")
    plot_pareto_frontier(cps_data, wgsc_data)
    plot_regime_comparison(cps_data, wgsc_data)
    plot_threshold_sweep(cps_data)
    plot_holdout_comparison(cps_data)
    print("\nAll figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()
