"""Generate E2 Pareto frontier figure: RMSE vs Sign Accuracy for all formulations.

Reads pareto_compiled.json, plots each formulation with error bars,
highlights Pareto-optimal points, draws the frontier line, and adds
Spalding baseline reference lines.

Usage (from project root):
    python3 codes/plot_pareto_frontier.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "codes" / "results"
FIG_DIR = PROJECT / "codes" / "figures"
MS_FIG_DIR = PROJECT / "manuscript" / "figures"

# ---------------------------------------------------------------------------
# Style config per formulation
# ---------------------------------------------------------------------------
STYLE = {
    "AP-DNWF":     {"marker": "o",  "color": "#1f77b4", "ms": 10, "zorder": 5},
    "ER-DNWF":     {"marker": "s",  "color": "#ff7f0e", "ms": 10, "zorder": 5},
    "ED-PWL":      {"marker": "^",  "color": "#2ca02c", "ms": 9,  "zorder": 4},
    "ED-SIG":      {"marker": "v",  "color": "#9467bd", "ms": 9,  "zorder": 4},
    "GeoDropout":  {"marker": "D",  "color": "#8c564b", "ms": 8,  "zorder": 4},
    "DNCWF":       {"marker": "P",  "color": "#e377c2", "ms": 9,  "zorder": 4},
    "FormNEQ":     {"marker": "X",  "color": "#7f7f7f", "ms": 10, "zorder": 3},
}

# Label offsets (dx, dy) for annotation placement to avoid overlaps
LABEL_OFFSETS = {
    "AP-DNWF":    (0.08,  -0.025),
    "ER-DNWF":    (0.08,   0.015),
    "ED-PWL":     (0.08,   0.015),
    "ED-SIG":     (-0.30,  0.025),
    "GeoDropout": (0.08,  -0.025),
    "DNCWF":      (-0.35,  0.025),
}


def load_data() -> dict:
    path = RESULTS / "pareto_compiled.json"
    with open(path) as f:
        return json.load(f)


def build_pareto_status(data: dict) -> dict[str, str]:
    """Return {label: status} from the pareto_frontier list."""
    return {p["label"]: p["status"] for p in data["pareto_frontier"]}


def plot_pareto(data: dict):
    """Main plotting function."""
    formulations = data["formulations"]
    baselines = data["baselines"]
    pareto_status = build_pareto_status(data)

    spalding_rmse = baselines["spalding"]["rmse"]
    spalding_sign = baselines["spalding"]["sign"]

    # -----------------------------------------------------------------------
    # Set up figure with publication-quality defaults
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "font.family": "serif",
        "mathtext.fontset": "cm",
    })

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    # -----------------------------------------------------------------------
    # Spalding baseline reference lines
    # -----------------------------------------------------------------------
    ax.axvline(spalding_rmse, color="gray", linestyle="--", linewidth=1.0,
               alpha=0.6, zorder=1)
    ax.axhline(spalding_sign, color="gray", linestyle="--", linewidth=1.0,
               alpha=0.6, zorder=1)
    # Label at intersection
    ax.annotate("Spalding",
                xy=(spalding_rmse, spalding_sign),
                xytext=(spalding_rmse * 1.08, spalding_sign + 0.025),
                fontsize=9, color="gray", fontstyle="italic",
                arrowprops=dict(arrowstyle="-", color="gray", alpha=0.4),
                zorder=2)

    # -----------------------------------------------------------------------
    # Plot each formulation (skip FormNEQ -- off-scale)
    # -----------------------------------------------------------------------
    plotted_labels = []
    pareto_points = []  # (rmse, sign, label) for Pareto-optimal points in view

    for label, fdata in formulations.items():
        if label == "FormNEQ":
            continue  # off-scale, handled with annotation below

        sty = STYLE[label]
        rmse = fdata["rmse_mean"]
        sign = fdata["sign_mean"]
        rmse_err = fdata["rmse_std"]
        sign_err = fdata["sign_std"]
        r5_sign = fdata["r5_sign_mean"]

        is_pareto = (pareto_status.get(label) == "PARETO-OPTIMAL")

        # Error bars
        ax.errorbar(
            rmse, sign,
            xerr=rmse_err, yerr=sign_err,
            fmt=sty["marker"],
            markersize=sty["ms"],
            color=sty["color"],
            markeredgecolor="black" if is_pareto else sty["color"],
            markeredgewidth=1.8 if is_pareto else 0.5,
            capsize=4,
            capthick=1.2,
            elinewidth=1.2,
            linewidth=1.5,
            zorder=sty["zorder"],
            label=f'{label} (RMSE={rmse:.1f}, Sign={sign*100:.1f}%)',
        )

        # Formulation name annotation
        dx, dy = LABEL_OFFSETS.get(label, (0.08, 0.015))
        # Convert dx from log-space fraction
        text_x = rmse * (10 ** dx)
        text_y = sign + dy
        ax.annotate(
            label,
            xy=(rmse, sign),
            xytext=(text_x, text_y),
            fontsize=8.5,
            color=sty["color"],
            fontweight="bold" if is_pareto else "normal",
            zorder=6,
        )

        # R5 sign accuracy annotation (secondary)
        ax.annotate(
            f"R5: {r5_sign*100:.0f}%",
            xy=(rmse, sign),
            xytext=(text_x, text_y - 0.032),
            fontsize=7,
            color=sty["color"],
            alpha=0.7,
            zorder=6,
        )

        if is_pareto:
            pareto_points.append((rmse, sign))

        plotted_labels.append(label)

    # -----------------------------------------------------------------------
    # Pareto frontier line (connect Pareto-optimal points, sorted by RMSE)
    # -----------------------------------------------------------------------
    if len(pareto_points) >= 2:
        pareto_points.sort(key=lambda p: p[0])
        p_rmse = [p[0] for p in pareto_points]
        p_sign = [p[1] for p in pareto_points]
        ax.plot(p_rmse, p_sign, "k--", linewidth=1.5, alpha=0.5, zorder=3,
                label="Pareto frontier")

    # -----------------------------------------------------------------------
    # FormNEQ off-scale annotation
    # -----------------------------------------------------------------------
    fneq = formulations["FormNEQ"]
    ax.annotate(
        f'FormNEQ\n(RMSE={fneq["rmse_mean"]:.0f},\n'
        f' Sign={fneq["sign_mean"]*100:.1f}%,\n'
        f' R5: {fneq["r5_sign_mean"]*100:.0f}%)',
        xy=(0.98, 0.55),
        xycoords="axes fraction",
        fontsize=8,
        color=STYLE["FormNEQ"]["color"],
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                  edgecolor=STYLE["FormNEQ"]["color"], alpha=0.85),
        zorder=7,
    )

    # -----------------------------------------------------------------------
    # Axes
    # -----------------------------------------------------------------------
    ax.set_xscale("log")
    ax.set_xlabel("Overall RMSE (log scale)")
    ax.set_ylabel("Sign Accuracy")
    ax.set_title("E2 Pareto Frontier: RMSE vs Sign Accuracy")

    # Axis limits
    ax.set_xlim(2.0, 25.0)
    ax.set_ylim(0.50, 1.00)

    # Format x-axis ticks nicely for log scale with few decades
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks([2, 3, 4, 5, 7, 10, 15, 20])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())

    # Y-axis as percentage-like
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0))

    ax.grid(True, alpha=0.25, which="both")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9,
              edgecolor="lightgray")

    # -----------------------------------------------------------------------
    # Shaded region: "better than Spalding" quadrant
    # -----------------------------------------------------------------------
    ax.axvspan(ax.get_xlim()[0], spalding_rmse,
               ymin=(spalding_sign - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0]),
               ymax=1.0,
               color="green", alpha=0.04, zorder=0)

    fig.tight_layout()

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MS_FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig.savefig(FIG_DIR / "fig_pareto_frontier.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_pareto_frontier.png", dpi=300, bbox_inches="tight")
    fig.savefig(MS_FIG_DIR / "fig2_pareto_frontier.pdf", dpi=300, bbox_inches="tight")

    plt.close(fig)
    print(f"Saved: {FIG_DIR / 'fig_pareto_frontier.pdf'}")
    print(f"Saved: {FIG_DIR / 'fig_pareto_frontier.png'}")
    print(f"Saved: {MS_FIG_DIR / 'fig2_pareto_frontier.pdf'}")


def main():
    print("Loading pareto_compiled.json ...")
    data = load_data()

    print(f"Found {len(data['formulations'])} formulations, "
          f"{len(data['pareto_frontier'])} Pareto entries.")

    # Quick summary
    for p in data["pareto_frontier"]:
        flag = " *" if p["status"] == "PARETO-OPTIMAL" else ""
        print(f"  {p['label']:12s}  RMSE={p['rmse']:10.2f}  "
              f"Sign={p['sign']*100:5.1f}%  {p['status']}{flag}")

    print("\nPlotting Pareto frontier ...")
    plot_pareto(data)
    print("Done.")


if __name__ == "__main__":
    main()
