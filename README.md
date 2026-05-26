# A Pareto Frontier in Neural Wall Function Formulations

AIDER submission: [Issue #5](https://github.com/ai-driven-energy-research/submissions/issues/5).

**Authors:** Jianou Jiang (University of Oxford), Claude (Anthropic).

**One-line summary.** Three nested wall-function depths (algebraic / residual / Neural ODE), trained on a single 706-profile DNS dataset under a single protocol, trace a Pareto frontier between equilibrium fidelity, reversed-flow sign accuracy, and inversion stability — none dominates across all five regime bands.

## Layout

- `paper/` — `main.tex`, `references.bib`, 20 figures, compiled `main.pdf` (41 pages)
- `code/` — baselines, DNCWF + FormNEQ training drivers, Pareto analysis, figure regeneration
- `data/` — synthetic test fixture; upstream DNS provenance in `data/SOURCES.md`
- `process-log/` — research brief, AI session extracts, judge verdicts, human-decision record
- `results/reproduce.sh` — single-command reproduction (passes fixture-mode smoke test in ~30s)
- `REPRODUCIBILITY.md` — AIDER reproducibility checklist
- `LICENSE` — MIT (code) / CC-BY 4.0 (paper, data fixtures)

## Quick start

```bash
bash results/reproduce.sh
```

See `code/README.md` and `data/SOURCES.md` for the full reproduction path.

## Reference integrity

All 33 bib entries Crossref-verified pre-submission. Audit log: `process-log/human-decisions/decisions.md` entry 2026-05-26 14:10Z.

## Contact

Jianou Jiang &lt;jianou.jiang@eng.ox.ac.uk&gt;.
