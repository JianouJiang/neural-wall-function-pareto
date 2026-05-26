# Stage-1 Research Brief — iter9 manuscript line

Distilled from 20 rounds of Worker–Judge iteration over 2026-04-16 to 2026-04-23 in the parent paper-factory-lean project `neural_ode_wall_function`. This is the Director + Librarian + Worker consensus output that gated entry to Stage 2.

## Research direction

**Question.** Can the structural depth of a neural wall function — algebraic (Depth 0), residual-correction (Depth 1), or Neural ODE (Depth 2) — be isolated as the *only* independent variable in a controlled comparison, so that performance gaps map back to architecture rather than experimental setup?

**Why it matters.** The 2019–2025 ML-wall-function literature (Lozano-Durán & Bae 2023; Bin & Park 2022; Dupuy et al. 2023; Vadrot et al. 2023; Yang et al. 2019 PINN; Bae & Koumoutsakos 2022) each used different training data, evaluation metrics, baselines, and deployment loops. The architectural choice is therefore confounded with the experimental setup. No prior paper holds dataset + protocol + feature vector + optimiser constant across formulation depths.

## Methods

Three nested formulations with strict feature/optimiser/data sharing:

- **Depth 0** — closed-form Spalding 1961, Reichardt 1951, Werner–Wengle 1993, Musker 1979 (no learning).
- **Depth 1** — Direct Neural Correction Wall Function (DNCWF): single-pass MLP parameterising Duprat coefficients with structural no-slip enforcement and asymptotic-preserving blending. 10,845 parameters.
- **Depth 2** — Form-NEQ: equilibrium boundary-layer ODE with embedded streamwise ∂p/∂x source, integrated with `torchdiffeq` (fixed-step Euler, 64 levels), with a sign-unrestricted learned correction `g_θ`. 12,254 parameters.

Training tensor: 706 DNS profiles from 8 planar geometries spanning $\mathrm{Re}_\tau \in [180, 5200]$ in Duprat hybrid coordinates. 6-dim feature vector identical across formulations.

## Killer-gate criteria (Stage-1 fixed in metrics.json before Stage 2 began)

1. **K1 — Sign accuracy.** Depth 2 ≥ 90% wall-stress-sign accuracy on held-out periodic-hill bubble. *Passed* (98.2%, single seed).
2. **K2 — Equilibrium fidelity.** Depth 1 ≤ 20% RMSE penalty on R1 (ZPG channel) vs Reichardt. *Marginal* (15%; carried as a Pareto-frontier finding rather than a defeat).
3. **K3 — A-posteriori coupling.** Newton–Raphson inversion ≥ 60% convergence on R4. *Failed* (42% overall, 0% R4). Recorded as a structural deployment limitation rather than as a model defect, and surfaced in the abstract + §6.4.
4. **K4 — Multi-seed bracketing.** ≥ 5 seeds on the headline DNCWF result. *Passed*. Depth-2 multi-seed bracketing carried as future work (single seed in this paper).

## Critical reviewer-agent challenges that shaped the paper

- **JFM-style hostile review (compass artifact, 2026-04-24).** Stress-tested the iter9 draft against ten failure modes a JFM editor would invoke. Of those ten, five led directly to text changes in the final manuscript: (i) Theorem 1 restated as a separation-point monotonicity lemma rather than a no-go theorem; (ii) the "34% improvement" framing softened to a per-band footing with explicit comparator caveats; (iii) the Newton–Raphson failure surfaced into the abstract; (iv) the comparator gap to Lozano-Durán & Bae 2023 / Bin & Park 2022 explicitly addressed in §2; (v) scope-and-history disclosed in §1.4.

- **Statistician audit (2026-04-22).** Required 5-seed bootstrap on the DNCWF aggregate-RMSE headline and forced the single-seed FormNEQ result to be flagged as such in both abstract and §5.3.

- **Editor audit (2026-04-24).** Forced removal of all "first" / "novel" / "unprecedented" claims in favour of within-protocol-comparison framing, on the grounds that several earlier ML wall closures (notably Lozano-Durán & Bae 2023, Bin & Park 2022) already demonstrate reversed-flow capability.

## Deliverables that went into the iter9 snapshot

- `manuscript/main.tex` — 1,134-line LaTeX manuscript in `elsarticle` preprint format
- `manuscript/references.bib` — 36 entries (reduced to 33 in this AIDER submission after the 2026-05-26 Crossref audit)
- 20 figures in `manuscript/figures/` (PDF + PNG)
- 12 leaf nodes explored on the Stage-2 development tree before L5 YES on the iter9 path (path summary in `iter9_ledger_extract.jsonl`)
