# AI Session Logs

The autonomous pipeline that produced this paper logs every Worker/Judge/Statistician/Editor/Illustrator turn into `paper-factory-lean/projects/neural_ode_wall_function/logs/`. The full archive (≈ 380 MB of structured JSONL) is preserved verbatim in that parent repository and is referenced from this submission rather than being re-bundled here (file-size and inode-count constraints on GitHub make 380 MB impractical inside the submission repo).

## What's reproduced inside this directory

- `iter9_research_brief.md` — the Stage-1 consolidated research brief (Director + Librarian output) that seeded the iter9 manuscript line.
- `iter9_ledger_extract.jsonl` — the Stage-2 attempt ledger filtered to the path that reached the iter9_polished L5 YES verdict (12 nodes; the wider tree had 47 leaves before convergence).
- `iter9_judge_verdicts.md` — the six binary YES/NO Judge verdicts (L0 → L5) on the iter9 path with the verbatim reasoning each Judge turn provided.

## How to retrieve the full transcript archive

```bash
# From a clone of the parent paper-factory-lean repository
ls projects/neural_ode_wall_function/logs/
# WORKER.log JUDGE.log STATISTICIAN.log EDITOR.log ILLUSTRATOR.log
```

The parent repository is not yet public. The corresponding-author will provide read-access on request (`jianou.jiang@eng.ox.ac.uk`) until the AIDER acceptance process completes, after which the parent repository will be open-sourced under the same `ai-driven-energy-research` GitHub organisation.

## AI model disclosure

All five reviewer-agent roles (Worker, Judge, Statistician, Editor, Illustrator) and the two Stage-1 agents (Director, Librarian) were instances of **Claude Sonnet 4.6** (Anthropic), invoked via the Claude Code CLI 0.42.x. No other LLM, image generator, or external model was used in the production of this paper.
