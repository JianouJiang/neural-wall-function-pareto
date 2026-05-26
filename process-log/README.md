# Process Log

This paper was produced by **paper-factory-lean** — a 2-stage autonomous pipeline with a Worker + Judge core and four reviewer-agents (Statistician, Editor, Illustrator, Director, Librarian) in support.

## AI tools

All seven agents are **Claude Sonnet 4.6** (Anthropic), invoked via Claude Code CLI 0.42.x. No other LLM or external generation model was used.

## Workflow

- **Stage 1 (Research, 20 rounds)** — Worker + Judge iterate over literature survey → methods → metrics → killer-gate criteria.
- **Stage 2 (Development, binary-tree DFS)** — Six levels (L0–L5) with binary YES/NO gates and backtracking. The iter9_polished snapshot in this submission corresponds to the L5 YES verdict on the Pareto-frontier framing.

## Files

- `README.md` — this overview
- `SCOPE_NOTES.md` — honest scope statements (a-priori only; reproduce.sh fixture-mode coverage; etc.)
- `ai-sessions/` — research brief, ledger extract (202 entries from the iter9 window), judge verdicts
- `human-decisions/decisions.md` — seven significant human interventions, including the 2026-05-26 14:10Z Crossref reference audit

## Full raw archive

The full 380 MB of agent transcripts is preserved in the parent `paper-factory-lean` repository under `projects/neural_ode_wall_function/logs/`. Read-access available on request (`jianou.jiang@eng.ox.ac.uk`) pending the parent repository's open-sourcing on AIDER acceptance.
