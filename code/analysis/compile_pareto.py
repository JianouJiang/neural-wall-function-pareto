"""Compile Pareto frontier across all formulations for Level 2 results."""
import json
import numpy as np
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def load_ed_runs(path, label):
    with open(path) as f:
        data = json.load(f)
    rows = []
    for run in data["runs"]:
        te = run["train_eval"]
        he = run.get("holdout_eval", {})
        rows.append({
            "label": label,
            "seed": run["seed"],
            "n_params": run["n_params"],
            "rmse": te["overall_rmse"],
            "per_regime": te["per_regime"],
            "sign": te["sign_accuracy"],
            "sign_per_regime": te.get("sign_accuracy_per_regime", {}),
            "holdout_ph_inf": he.get("periodic_hills_infamily", {}).get("overall_rmse"),
            "holdout_ph_param": he.get("periodic_hills_param", {}).get("overall_rmse"),
            "holdout_sep": he.get("separation_bubble", {}).get("overall_rmse"),
            "holdout_ph_inf_sign": he.get("periodic_hills_infamily", {}).get("sign_accuracy"),
            "holdout_ph_param_sign": he.get("periodic_hills_param", {}).get("sign_accuracy"),
            "holdout_sep_sign": he.get("separation_bubble", {}).get("sign_accuracy"),
        })
    return rows


def load_ap_run(path, label):
    with open(path) as f:
        data = json.load(f)
    ho = data.get("holdout", {})
    return {
        "label": label,
        "seed": data["seed"],
        "n_params": data["params"],
        "rmse": data["eval_train_rmse"],
        "per_regime": data["eval_train_per_regime"],
        "sign": data["sign_accuracy"],
        "sign_per_regime": data.get("sign_per_regime", {}),
        "holdout_ph_inf": ho.get("periodic_hills_infamily", {}).get("model_rmse"),
        "holdout_ph_param": ho.get("periodic_hills_param", {}).get("model_rmse"),
        "holdout_sep": ho.get("separation_bubble", {}).get("model_rmse"),
        "holdout_ph_inf_sign": ho.get("periodic_hills_infamily", {}).get("sign_accuracy"),
        "holdout_ph_param_sign": ho.get("periodic_hills_param", {}).get("sign_accuracy"),
        "holdout_sep_sign": ho.get("separation_bubble", {}).get("sign_accuracy"),
    }


def mean_std(vals):
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def main():
    all_runs = []

    # ED-PWL (beta_c=0.5, 3 seeds)
    all_runs.extend(load_ed_runs(RESULTS / "ed_node000/results.json", "ED-PWL"))

    # ED-PWL ext (2 extra seeds)
    all_runs.extend(load_ed_runs(RESULTS / "ed_node000_ext/results.json", "ED-PWL"))

    # ED-Sigmoid
    all_runs.extend(load_ed_runs(RESULTS / "ed_node003_sigmoid/results.json", "ED-SIG"))

    # FormNEQ
    all_runs.extend(load_ed_runs(RESULTS / "neq_3seed_euler_v3/results.json", "FormNEQ"))

    # DNCWF
    all_runs.extend(load_ed_runs(RESULTS / "dncwf_706/results.json", "DNCWF"))

    # ER-DNWF (PWL gate on AP architecture, 5 seeds)
    all_runs.extend(load_ed_runs(RESULTS / "node003_er/results.json", "ER-DNWF"))

    # AP-DNWF (best stage per seed, all 5 seeds)
    for seed in [42, 123, 7, 2026, 314]:
        s1 = RESULTS / "ap_dnwf" / f"stage1_seed{seed}" / "results.json"
        s2 = RESULTS / "ap_dnwf" / f"stage2_seed{seed}" / "results.json"
        if s1.exists() and s2.exists():
            r1 = json.loads(s1.read_text())
            r2 = json.loads(s2.read_text())
            best = s2 if r2["eval_train_rmse"] < r1["eval_train_rmse"] else s1
            all_runs.append(load_ap_run(best, "AP-DNWF"))
        elif s1.exists():
            all_runs.append(load_ap_run(s1, "AP-DNWF"))
        elif s2.exists():
            all_runs.append(load_ap_run(s2, "AP-DNWF"))

    # GeoDropout (stage 1 checkpoints — all 3 seeds, including seed 7 which
    # converged to higher RMSE due to geometry-dropout training variance)
    for seed_dir in ["stage1_seed42", "stage1_seed123", "stage1_seed7"]:
        p = RESULTS / "ap_dnwf_geodropout" / seed_dir / "results.json"
        if p.exists():
            all_runs.append(load_ap_run(p, "GeoDropout"))

    # Baselines
    with open(RESULTS / "ed_node000/results.json") as f:
        bl = json.load(f)["baselines"]
    spalding = bl["spalding_train"]
    reichardt = bl["reichardt_train"]
    ww = bl["werner_wengle_train"]
    spalding_ho = bl["spalding_holdout"]

    # Inference benchmark
    with open(RESULTS / "inference_benchmark.json") as f:
        inference = json.load(f)

    # Group by label
    labels = ["AP-DNWF", "GeoDropout", "ER-DNWF", "ED-PWL", "ED-SIG", "FormNEQ", "DNCWF"]

    print("=" * 120)
    print("PARETO FRONTIER: ALL FORMULATIONS vs BASELINES (706 training profiles)")
    print("=" * 120)

    # Baselines table
    print("\n--- CLASSICAL BASELINES ---")
    print(f"{'Method':<20} {'RMSE':>8} {'R1':>7} {'R2':>7} {'R3':>7} {'R4':>7} {'R5':>7} {'Sign%':>7} {'R5sign':>7}")
    print("-" * 90)
    for name, bl_data in [("Spalding", spalding), ("Reichardt", reichardt), ("Werner-Wengle", ww)]:
        pr = bl_data["per_regime"]
        print(f"{name:<20} {bl_data['overall_rmse']:>8.2f} "
              f"{pr.get('R1',0):>7.2f} {pr.get('R2',0):>7.2f} {pr.get('R3',0):>7.2f} "
              f"{pr.get('R4',0):>7.2f} {pr.get('R5',0):>7.2f} "
              f"{bl_data['sign_accuracy']:>6.1%} "
              f"{bl_data.get('sign_accuracy_per_regime',{}).get('R5',0):>6.1%}")

    # ML methods table (per-seed)
    print("\n--- ML FORMULATIONS (per-seed) ---")
    print(f"{'Method':<15} {'Seed':>5} {'Params':>7} {'RMSE':>8} {'R1':>7} {'R2':>7} {'R3':>7} "
          f"{'R4':>7} {'R5':>7} {'Sign%':>7} {'R5sign':>7} {'PH_inf':>8} {'PH_par':>8} {'SepBub':>8}")
    print("-" * 140)
    for label in labels:
        runs = [r for r in all_runs if r["label"] == label]
        for r in sorted(runs, key=lambda x: x["seed"]):
            pr = r["per_regime"]
            sr = r.get("sign_per_regime", {})
            print(f"{label:<15} {r['seed']:>5} {r['n_params']:>7} {r['rmse']:>8.2f} "
                  f"{pr.get('R1',0):>7.2f} {pr.get('R2',0):>7.2f} {pr.get('R3',0):>7.2f} "
                  f"{pr.get('R4',0):>7.2f} {pr.get('R5',0):>7.2f} "
                  f"{r['sign']:>6.1%} "
                  f"{sr.get('R5',0):>6.1%} "
                  f"{r.get('holdout_ph_inf', float('nan')):>8.2f} "
                  f"{r.get('holdout_ph_param', float('nan')):>8.2f} "
                  f"{r.get('holdout_sep', float('nan')):>8.2f}")
        if runs:
            print()

    # Summary table (mean ± std)
    print("\n--- SUMMARY (mean ± std across seeds) ---")
    sp_rmse = spalding["overall_rmse"]

    summary = {}
    for label in labels:
        runs = [r for r in all_runs if r["label"] == label]
        if not runs:
            continue
        rmses = [r["rmse"] for r in runs]
        signs = [r["sign"] for r in runs]
        r5_signs = [r.get("sign_per_regime", {}).get("R5", 0) for r in runs]
        ph_inf = [r["holdout_ph_inf"] for r in runs if r.get("holdout_ph_inf") is not None]
        ph_par = [r["holdout_ph_param"] for r in runs if r.get("holdout_ph_param") is not None]
        sep = [r["holdout_sep"] for r in runs if r.get("holdout_sep") is not None]

        per_regime_means = {}
        for regime in ["R1", "R2", "R3", "R4", "R5"]:
            vals = [r["per_regime"].get(regime, 0) for r in runs]
            per_regime_means[regime] = mean_std(vals)

        rmse_m, rmse_s = mean_std(rmses)
        sign_m, sign_s = mean_std(signs)
        r5sign_m, r5sign_s = mean_std(r5_signs)
        improvement = (1 - rmse_m / sp_rmse) * 100

        summary[label] = {
            "n_seeds": len(runs),
            "n_params": runs[0]["n_params"],
            "rmse": (rmse_m, rmse_s),
            "improvement": improvement,
            "sign": (sign_m, sign_s),
            "r5_sign": (r5sign_m, r5sign_s),
            "per_regime": per_regime_means,
            "holdout_ph_inf": mean_std(ph_inf),
            "holdout_ph_param": mean_std(ph_par),
            "holdout_sep": mean_std(sep),
        }

    header = (f"{'Method':<15} {'Seeds':>5} {'Params':>7} {'RMSE':>14} {'Improv%':>8} "
              f"{'Sign%':>12} {'R5sign%':>12} {'PH_inf':>14} {'PH_par':>14} {'SepBub':>14}")
    print(header)
    print("-" * len(header))

    for label in labels:
        if label not in summary:
            continue
        s = summary[label]
        rm, rs = s["rmse"]
        sm, ss = s["sign"]
        r5m, r5s = s["r5_sign"]
        phi_m, phi_s = s["holdout_ph_inf"]
        php_m, php_s = s["holdout_ph_param"]
        sep_m, sep_s = s["holdout_sep"]

        print(f"{label:<15} {s['n_seeds']:>5} {s['n_params']:>7} "
              f"{rm:>7.2f}±{rs:>4.2f} {s['improvement']:>7.1f}% "
              f"{sm:>5.1%}±{ss:>4.1%} {r5m:>5.1%}±{r5s:>4.1%} "
              f"{phi_m:>7.2f}±{phi_s:>4.2f} {php_m:>7.2f}±{php_s:>4.2f} "
              f"{sep_m:>7.2f}±{sep_s:>4.2f}")

    # Per-regime RMSE comparison
    print("\n--- PER-REGIME RMSE (mean across seeds) ---")
    print(f"{'Method':<15} {'R1':>12} {'R2':>12} {'R3':>12} {'R4':>12} {'R5':>12}")
    print("-" * 75)
    sp_pr = spalding["per_regime"]
    print(f"{'Spalding':<15} {sp_pr['R1']:>12.2f} {sp_pr['R2']:>12.2f} "
          f"{sp_pr['R3']:>12.2f} {sp_pr['R4']:>12.2f} {sp_pr['R5']:>12.2f}")
    for label in labels:
        if label not in summary:
            continue
        pr = summary[label]["per_regime"]
        parts = []
        for regime in ["R1", "R2", "R3", "R4", "R5"]:
            m, s = pr[regime]
            parts.append(f"{m:>6.2f}±{s:>3.2f}")
        print(f"{label:<15} {'  '.join(parts)}")

    # Non-regression check (R1/R2)
    print("\n--- NON-REGRESSION CHECK (R1/R2 vs Spalding) ---")
    sp_r1 = spalding["per_regime"]["R1"]
    sp_r2 = spalding["per_regime"]["R2"]
    print(f"Spalding R1={sp_r1:.3f}, R2={sp_r2:.3f}")
    for label in labels:
        if label not in summary:
            continue
        pr = summary[label]["per_regime"]
        r1m, _ = pr["R1"]
        r2m, _ = pr["R2"]
        r1_reg = ((r1m / sp_r1) - 1) * 100
        r2_reg = ((r2m / sp_r2) - 1) * 100
        status = "PASS" if r1_reg <= 0 and r2_reg <= 0 else "FAIL"
        print(f"  {label:<15} R1={r1m:.3f} ({r1_reg:+.1f}%), R2={r2m:.3f} ({r2_reg:+.1f}%)  [{status}]")

    # Inference cost
    print("\n--- INFERENCE COST ---")
    for name, data in inference.items():
        print(f"  {name:<25} {data['time_ms']:>8.1f} ms  ({data['ratio_vs_spalding']:.2f}x Spalding)")

    # Pareto frontier identification
    print("\n--- PARETO FRONTIER (RMSE vs R5 Sign Accuracy) ---")
    print("A formulation is Pareto-optimal if no other has BOTH lower RMSE AND higher R5 sign.")

    pareto_points = []
    for label in labels:
        if label not in summary:
            continue
        s = summary[label]
        rm, _ = s["rmse"]
        r5m, _ = s["r5_sign"]
        sm, _ = s["sign"]
        pareto_points.append((label, rm, sm, r5m, s["n_params"]))

    pareto_optimal = []
    for i, (name, rmse, sign, r5sign, params) in enumerate(pareto_points):
        dominated = False
        for j, (name2, rmse2, sign2, r5sign2, params2) in enumerate(pareto_points):
            if i != j and rmse2 <= rmse and r5sign2 >= r5sign and (rmse2 < rmse or r5sign2 > r5sign):
                dominated = True
                break
        status = "PARETO-OPTIMAL" if not dominated else "dominated"
        pareto_optimal.append((name, rmse, sign, r5sign, params, status))
        print(f"  {name:<15} RMSE={rmse:>10.2f}  sign={sign:>6.1%}  R5sign={r5sign:>6.1%}  params={params:>6}  [{status}]")

    # Save compiled results
    output = {
        "baselines": {
            "spalding": {"rmse": spalding["overall_rmse"],
                        "per_regime": spalding["per_regime"],
                        "sign": spalding["sign_accuracy"],
                        "sign_per_regime": spalding.get("sign_accuracy_per_regime", {})},
            "reichardt": {"rmse": reichardt["overall_rmse"]},
            "werner_wengle": {"rmse": ww["overall_rmse"]},
            "spalding_holdout": spalding_ho,
        },
        "formulations": {},
        "inference_cost": inference,
        "pareto_frontier": [
            {"label": n, "rmse": r, "sign": s, "r5_sign": r5, "params": p, "status": st}
            for n, r, s, r5, p, st in pareto_optimal
        ],
    }

    for label in labels:
        if label not in summary:
            continue
        s = summary[label]
        rm, rs = s["rmse"]
        sm, ss = s["sign"]
        r5m, r5s = s["r5_sign"]
        phi_m, phi_s = s["holdout_ph_inf"]
        php_m, php_s = s["holdout_ph_param"]
        sep_m, sep_s = s["holdout_sep"]

        output["formulations"][label] = {
            "n_seeds": s["n_seeds"],
            "n_params": s["n_params"],
            "rmse_mean": rm, "rmse_std": rs,
            "improvement_pct": s["improvement"],
            "sign_mean": sm, "sign_std": ss,
            "r5_sign_mean": r5m, "r5_sign_std": r5s,
            "per_regime_mean": {k: v[0] for k, v in s["per_regime"].items()},
            "holdout_ph_infamily": {"rmse_mean": phi_m, "rmse_std": phi_s},
            "holdout_ph_param": {"rmse_mean": php_m, "rmse_std": php_s},
            "holdout_sep_bubble": {"rmse_mean": sep_m, "rmse_std": sep_s},
        }

    out_path = RESULTS / "pareto_compiled.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nCompiled results saved to {out_path}")


if __name__ == "__main__":
    main()
