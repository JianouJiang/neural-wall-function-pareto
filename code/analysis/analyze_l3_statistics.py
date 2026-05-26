#!/usr/bin/env python3
"""Level 3 statistical analysis for node_014.

Computes statistical significance tests across formulations, per-regime
breakdown, and holdout generalization analysis. Outputs JSON for figure
compilation and results.md generation.
"""
import json
import numpy as np
from pathlib import Path
from scipy import stats

RESULTS_DIR = Path(__file__).parent / "results"
OUTPUT = RESULTS_DIR / "l3_statistical_tests.json"


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def load_pareto():
    with open(RESULTS_DIR / "pareto_compiled.json") as f:
        return json.load(f)


def load_comprehensive():
    with open(RESULTS_DIR / "L3_comprehensive.json") as f:
        return json.load(f)


def load_logo():
    with open(RESULTS_DIR / "logo_cv_all" / "logo_cv_all_results.json") as f:
        return json.load(f)


def load_barriers():
    with open(RESULTS_DIR / "e5_barrier_metrics.json") as f:
        return json.load(f)


def load_retau():
    with open(RESULTS_DIR / "e3_retau_analysis.json") as f:
        return json.load(f)


def load_deployment():
    dp = RESULTS_DIR / "deployment_eval"
    files = sorted(dp.glob("*.json"))
    if files:
        with open(files[0]) as f:
            return json.load(f)
    return None


def extract_per_seed_rmse(comp, formulation):
    """Extract list of per-seed RMSE values from L3_comprehensive."""
    entry = comp.get(formulation, {})
    seeds = entry.get("seeds", [])
    return [s["train"]["overall_rmse"] for s in seeds if "train" in s]


def extract_per_seed_sign(comp, formulation):
    entry = comp.get(formulation, {})
    seeds = entry.get("seeds", [])
    return [s["train"]["sign_accuracy"] for s in seeds if "train" in s]


def extract_per_seed_holdout_rmse(comp, formulation, holdout_key):
    entry = comp.get(formulation, {})
    seeds = entry.get("seeds", [])
    results = []
    for s in seeds:
        if holdout_key in s:
            h = s[holdout_key]
            if isinstance(h, dict) and "overall_rmse" in h:
                results.append(h["overall_rmse"])
    return results


def pairwise_tests(comp, formulations, metric_fn, metric_name):
    """Run Wilcoxon signed-rank or Mann-Whitney U between all formulation pairs."""
    results = {}
    for i, f1 in enumerate(formulations):
        vals1 = metric_fn(comp, f1)
        for f2 in formulations[i+1:]:
            vals2 = metric_fn(comp, f2)
            n1, n2 = len(vals1), len(vals2)
            pair_key = f"{f1} vs {f2}"

            if n1 < 2 or n2 < 2:
                results[pair_key] = {
                    "test": "insufficient_data",
                    "n1": n1, "n2": n2,
                    "mean1": float(np.mean(vals1)) if vals1 else None,
                    "mean2": float(np.mean(vals2)) if vals2 else None,
                }
                continue

            if n1 == n2 and n1 >= 3:
                try:
                    stat, p = stats.wilcoxon(vals1, vals2)
                    test_name = "wilcoxon_signed_rank"
                except ValueError:
                    stat, p = stats.mannwhitneyu(vals1, vals2, alternative="two-sided")
                    test_name = "mann_whitney_u"
            else:
                stat, p = stats.mannwhitneyu(vals1, vals2, alternative="two-sided")
                test_name = "mann_whitney_u"

            results[pair_key] = {
                "test": test_name,
                "statistic": float(stat),
                "p_value": float(p),
                "significant_005": p < 0.05,
                "significant_001": p < 0.01,
                "n1": n1, "n2": n2,
                "mean1": float(np.mean(vals1)),
                "std1": float(np.std(vals1, ddof=1)) if n1 > 1 else 0.0,
                "mean2": float(np.mean(vals2)),
                "std2": float(np.std(vals2, ddof=1)) if n2 > 1 else 0.0,
                "effect_size_pct": float((np.mean(vals2) - np.mean(vals1)) / np.mean(vals1) * 100),
            }
    return results


def formulation_summary_table(pareto, comp):
    """Build comprehensive summary table with all formulations."""
    baselines = pareto["baselines"]
    spalding_rmse = baselines["spalding"]["rmse"]

    rows = []
    for name, data in pareto["formulations"].items():
        row = {
            "formulation": name,
            "n_seeds": data["n_seeds"],
            "n_params": data["n_params"],
            "rmse_mean": data["rmse_mean"],
            "rmse_std": data["rmse_std"],
            "improvement_pct": data["improvement_pct"],
            "sign_mean": data["sign_mean"],
            "sign_std": data["sign_std"],
            "r5_sign_mean": data["r5_sign_mean"],
            "r5_sign_std": data["r5_sign_std"],
            "per_regime_mean": data["per_regime_mean"],
        }
        # Holdout data
        for hk in ["holdout_ph_infamily", "holdout_ph_param", "holdout_sep_bubble"]:
            if hk in data:
                row[f"{hk}_rmse_mean"] = data[hk]["rmse_mean"]
                row[f"{hk}_rmse_std"] = data[hk]["rmse_std"]
        rows.append(row)

    return rows


def regime_attribution_analysis(pareto):
    """Compute per-regime improvement over Spalding for each formulation."""
    spalding = pareto["baselines"]["spalding"]["per_regime"]
    results = {}
    for name, data in pareto["formulations"].items():
        if name == "FormNEQ":
            continue
        regime_improvement = {}
        for regime, sp_rmse in spalding.items():
            f_rmse = data["per_regime_mean"].get(regime)
            if f_rmse is not None and sp_rmse > 0:
                regime_improvement[regime] = {
                    "spalding_rmse": sp_rmse,
                    "formulation_rmse": f_rmse,
                    "improvement_pct": (sp_rmse - f_rmse) / sp_rmse * 100,
                    "absolute_reduction": sp_rmse - f_rmse,
                }
        results[name] = regime_improvement
    return results


def holdout_generalization_analysis(pareto):
    """Compute holdout generalization ratios."""
    results = {}
    for name, data in pareto["formulations"].items():
        if name == "FormNEQ":
            continue
        train_rmse = data["rmse_mean"]
        holdout = {}
        for hk, label in [("holdout_ph_infamily", "periodic_hills_infamily"),
                          ("holdout_ph_param", "periodic_hills_parametric"),
                          ("holdout_sep_bubble", "separation_bubble")]:
            if hk in data:
                h_rmse = data[hk]["rmse_mean"]
                holdout[label] = {
                    "rmse_mean": h_rmse,
                    "rmse_std": data[hk]["rmse_std"],
                    "ratio_to_train": h_rmse / train_rmse if train_rmse > 0 else float("inf"),
                }
        results[name] = {"train_rmse": train_rmse, "holdout": holdout}
    return results


def logo_cv_analysis(logo_data):
    """Summarize LOGO cross-validation results."""
    summary = {}
    for formulation, folds in logo_data["results"].items():
        fold_results = []
        for fold in folds:
            fold_results.append({
                "held_out": fold["held_out_geometry"],
                "rmse_mean": fold["rmse_mean"],
                "rmse_std": fold["rmse_std"],
                "sign_mean": fold["sign_mean"],
                "sign_std": fold["sign_std"],
                "spalding_rmse": fold["spalding_rmse"],
                "improvement_pct": fold["improvement_over_spalding"] * 100,
                "n_train": fold["n_train"],
                "n_holdout": fold["n_holdout"],
            })
        summary[formulation] = fold_results
    return summary


def pareto_frontier_analysis(pareto):
    """Compute Pareto optimality in RMSE-sign space."""
    frontier = pareto["pareto_frontier"]
    optimal = [f for f in frontier if f["status"] == "PARETO-OPTIMAL"]
    dominated = [f for f in frontier if f["status"] == "dominated"]
    return {
        "optimal": optimal,
        "dominated": dominated,
        "n_optimal": len(optimal),
        "n_total": len(frontier),
    }


def main():
    print("Loading data...")
    pareto = load_pareto()
    comp = load_comprehensive()
    logo = load_logo()
    barriers = load_barriers()
    retau = load_retau()
    deployment = load_deployment()

    formulations = ["AP-DNWF", "GeoDropout", "ER-DNWF", "ED-PWL", "ED-SIG", "DNCWF"]

    print("Running pairwise statistical tests (RMSE)...")
    rmse_tests = pairwise_tests(comp, formulations, extract_per_seed_rmse, "rmse")

    print("Running pairwise statistical tests (sign accuracy)...")
    sign_tests = pairwise_tests(comp, formulations, extract_per_seed_sign, "sign")

    print("Building summary table...")
    summary = formulation_summary_table(pareto, comp)

    print("Computing regime attribution...")
    regime_attr = regime_attribution_analysis(pareto)

    print("Computing holdout generalization ratios...")
    holdout_gen = holdout_generalization_analysis(pareto)

    print("Analyzing LOGO cross-validation...")
    logo_summary = logo_cv_analysis(logo)

    print("Analyzing Pareto frontier...")
    pareto_analysis = pareto_frontier_analysis(pareto)

    output = {
        "summary_table": summary,
        "pairwise_rmse_tests": rmse_tests,
        "pairwise_sign_tests": sign_tests,
        "regime_attribution": regime_attr,
        "holdout_generalization": holdout_gen,
        "logo_cv_summary": logo_summary,
        "pareto_analysis": pareto_analysis,
        "barrier_metrics": barriers,
        "retau_analysis": retau,
        "deployment_eval": deployment,
        "spalding_baseline": {
            "overall_rmse": pareto["baselines"]["spalding"]["rmse"],
            "per_regime": pareto["baselines"]["spalding"]["per_regime"],
            "sign_accuracy": pareto["baselines"]["spalding"]["sign"],
        },
    }

    with open(OUTPUT, "w") as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)
    print(f"Written to {OUTPUT}")

    # Print key findings
    print("\n" + "="*70)
    print("KEY FINDINGS")
    print("="*70)

    best = min(summary, key=lambda r: r["rmse_mean"] if r["rmse_mean"] < 100 else float("inf"))
    print(f"\nBest RMSE: {best['formulation']} = {best['rmse_mean']:.2f} ± {best['rmse_std']:.2f}")
    print(f"  Improvement over Spalding: {best['improvement_pct']:.1f}%")

    best_sign = max(summary, key=lambda r: r["sign_mean"] if r["rmse_mean"] < 100 else 0)
    print(f"Best sign accuracy: {best_sign['formulation']} = {best_sign['sign_mean']*100:.1f}%")

    print("\nPer-regime best formulation:")
    for regime in ["R1", "R2", "R3", "R4", "R5"]:
        best_r = None
        best_rmse = float("inf")
        for name, attr in regime_attr.items():
            if regime in attr and attr[regime]["formulation_rmse"] < best_rmse:
                best_rmse = attr[regime]["formulation_rmse"]
                best_r = name
        if best_r:
            imp = regime_attr[best_r][regime]["improvement_pct"]
            print(f"  {regime}: {best_r} ({best_rmse:.2f}, {imp:+.1f}% vs Spalding)")

    print("\nHoldout generalization (RMSE ratio to training):")
    for name, gen in holdout_gen.items():
        sep = gen["holdout"].get("separation_bubble", {})
        ph = gen["holdout"].get("periodic_hills_infamily", {})
        if sep and ph:
            print(f"  {name}: PH={ph['ratio_to_train']:.2f}x, SB={sep['ratio_to_train']:.2f}x")

    print("\nLOGO cross-validation (held-out geometry RMSE):")
    for form, folds in logo_summary.items():
        for fold in folds:
            marker = "✓" if fold["improvement_pct"] > 0 else "✗"
            print(f"  {marker} {form} / {fold['held_out']}: {fold['rmse_mean']:.2f} "
                  f"(Spalding {fold['spalding_rmse']:.2f}, {fold['improvement_pct']:+.1f}%)")

    sig_pairs = [k for k, v in rmse_tests.items() if v.get("significant_005")]
    print(f"\nSignificant RMSE differences (p<0.05): {len(sig_pairs)}/{len(rmse_tests)}")
    for pair in sig_pairs:
        t = rmse_tests[pair]
        print(f"  {pair}: p={t['p_value']:.4f}, effect={t['effect_size_pct']:+.1f}%")


if __name__ == "__main__":
    main()
