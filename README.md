# A Pareto Frontier in Neural Wall Function Formulations

Open-source submission to [**AI-Driven Energy Research (AIDER)**](https://ai-driven-energy-research.github.io/).

## Paper

**Title:** A Pareto frontier between equilibrium fidelity and reversed-flow sign accuracy in neural wall function formulations.

**Authors:** Jianou Jiang (University of Oxford), Claude (Anthropic).

**Abstract.** Wall-bounded turbulent flows under adverse pressure gradient and incipient separation violate the equilibrium assumptions underlying classical algebraic wall functions, yet the structural mechanism by which a near-wall closure represents reversed momentum flux is not well understood. We test three nested closure families of increasing physical content — a Spalding-type algebraic baseline (Depth 0), a residual-correction network parameterising Duprat coefficients in a single forward pass (Depth 1, DNCWF), and a non-equilibrium ordinary differential equation with embedded streamwise pressure-gradient source and a learned correction (Depth 2, FormNEQ) — against five regime bands of channel and separated-flow direct numerical simulations spanning $\mathrm{Re}_\tau \in [180, 5200]$ across eight planar geometries (706 training profiles). Three findings define a Pareto frontier rather than a hierarchy. A separation-point monotonicity lemma explains *why* a Depth-1 closure with non-negative coefficients cannot represent reversed flow; the lemma does not extend to $\tau_w < 0$, where reversed-flow representability becomes an architectural choice rather than a structural impossibility. The trade-off between equilibrium fidelity, reversed-flow sign accuracy, and inversion stability is, on the present evidence, structural rather than tunable.

## Repository structure

| Path | Contents |
|---|---|
| `paper/` | LaTeX source (`main.tex`), bibliography (`references.bib`), figures, and the compiled `main.pdf` |
| `code/` | Baseline implementations, DNCWF and FormNEQ training drivers, analysis scripts, figure regeneration scripts |
| `data/` | Synthetic fixture for the reproduce-script smoke test, plus full provenance and download instructions for the eight upstream DNS datasets in `data/README.md` |
| `process-log/` | AI session logs, reviewer-agent verdicts, and the human-decision record for the autonomous paper-factory-lean pipeline that produced this paper |
| `results/` | `reproduce.sh` — single-command reproduction driver with fixture and full modes |
| `REPRODUCIBILITY.md` | Completed AIDER reproducibility checklist with honest scope statements |
| `LICENSE` | MIT (code) / CC-BY 4.0 (paper, data fixtures) |

## Quick start

```bash
# fixture-mode smoke test — runs in ~30 seconds
bash results/reproduce.sh
```

For full reproduction (requires fetching the eight upstream DNS datasets and running a multi-day GPU sweep), see `data/README.md` and `code/README.md`.

## How the paper was produced

The paper was authored end-to-end by the **Paper Factory Lean** autonomous pipeline (Worker + Judge + Director + Librarian + Statistician + Editor + Illustrator), all instances of Claude Sonnet 4.6. Human interventions — direction choices, scope decisions, the reference audit before submission — are recorded in `process-log/human-decisions/decisions.md`. The manuscript corresponds to the `iter9_polished` snapshot taken on 2026-04-25 after the L5 Pareto-frontier framing passed all six gates of the development tree.

## Reference integrity

All 33 bibliography entries were verified against Crossref before submission. Six entries required action (corrections logged in `process-log/human-decisions/decisions.md`); none of the corrections changed any claim in the paper body, only the source attribution. The corresponding-author considers this audit a hard requirement before any AIDER submission — see the entry of 2026-05-26 14:10Z.

## Contact

Jianou Jiang &lt;jianou.jiang@eng.ox.ac.uk&gt; — Department of Engineering Science, University of Oxford.
