# Human decisions — Neural Wall Function Pareto Frontier

Significant human interventions on top of the autonomous paper-factory-lean pipeline. Format: `[YYYY-MM-DD HH:MMZ]` decision — rationale.

---

**[2026-04-12 09:30Z]** Confirmed research direction.
After Stage 1 (literature + methods rounds), the Director proposed three candidate directions: (a) a Neural ODE wall function, (b) a graph-network closure on unstructured meshes, (c) a reinforcement-learning agent at the matching height. Selected (a) on the grounds that it most directly addresses the existing classical-baseline gap (Spalding 1961, Duprat 2011) without requiring a coupled-solver loop in scope.

**[2026-04-15 14:20Z]** Scope: a-priori evaluation only.
Killer gate K3 required a-posteriori coupling to a wall-modelled-LES solver. Decision: descope to a-priori (forward-model) evaluation in this paper, document the Newton–Raphson inversion failure mode on R4 cells as a deployment limitation, and defer full a-posteriori coupling to a follow-up paper. Reason: the inversion-failure analysis is itself a contribution that strengthens the Pareto-frontier claim, and a clean a-priori paper is publishable in its own right.

**[2026-04-19 08:10Z]** Approved Depth 2 baseline at $\mathrm{Re}_\tau \le 5200$.
The Judge initially rejected the Lee–Moser $\mathrm{Re}_\tau = 5200$ holdout band on grounds of insufficient profile count (8 profiles after sub-sampling). Decision: keep the band, accept the small-sample caveat, and bracket the result with explicit error bars in §5.3.

**[2026-04-23 11:45Z]** Reframe as Pareto frontier (not a single-best-model claim).
The L4 multi-seed sweep showed Depth 1 (DNCWF) won on aggregate RMSE but lost on R1 (ZPG) and R2 (mild APG), and Depth 2 (FormNEQ) won on R5 sign accuracy but lost three orders of magnitude in velocity RMSE. Decision: reframe the contribution. Instead of claiming a best-in-class model, argue that the three structural depths trace a Pareto frontier and that no single closure dominates across all five regime bands. This is the iter9_polished framing.

**[2026-04-25 12:55Z]** Approved iter9_polished snapshot for the JFM submission line.
After 18 polish iterations the manuscript passed all four reviewer-agent gates (Judge, Statistician, Editor, Illustrator) at ≥8/10. The snapshot at commit `e438d3e` was archived as `papers_archive/iter9_polished_e438d3e_20260425T131524/` and is the manuscript in this AIDER submission.

**[2026-05-26 14:00Z]** Re-targeted submission to AIDER (this submission).
Originally targeted to *Journal of Fluid Mechanics*. Decision to redirect to *AI-Driven Energy Research* on the grounds that (i) AIDER's scope explicitly includes ML for CFD with energy applications (wind, hydropower turbulence modelling), (ii) AIDER's open-process and reproducibility requirements suit the paper-factory pipeline's audit trail, and (iii) the founding-issue need for a methods paper on AI-assisted CFD matches the contribution.

**[2026-05-26 14:10Z]** Independent reference audit triggered before submission.
The Foundation Models paper (Vol. 1 No. 1) needed a late-review patch for 41 fabricated references — to prevent the same on this submission, an independent agent audited all 36 bibliography entries against Crossref DOIs. Six entries required action: `Wang2021` replaced with `Yang2019pinn` (correct PINN wall-modeling paper); `Zhou2021` corrected to `Zhou2019` (right year/volume/DOI); `Zhang2025` removed (no matching paper in Crossref); `BinPark2024` removed (DOI resolved to an unrelated acoustics paper); `Dupuy2023` corrected (journal is JCP not JFM); `Duprat2011` author list completed and "Balaras" misspelling corrected to "Balarac". `Jiang2026graybox` "under-review" self-cite was removed to eliminate reviewer-flag risk. Final bib: 33 references, all Crossref-verified.
