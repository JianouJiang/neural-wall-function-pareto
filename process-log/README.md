# Process Log — Neural Wall Function Pareto Frontier

## Research workflow overview

This paper was produced using the **Paper Factory Lean** autonomous agent pipeline (`/home/jianoujiang/Desktop/paper-factory-lean`). The pipeline runs a two-stage architecture:

1. **Stage 1 (Research, 20 rounds)** — Worker and Judge agents iterate over literature survey → methods identification → metrics definition → killer-gate criteria → consolidated research brief.
2. **Stage 2 (Development, Binary Tree DFS)** — Six levels (L0 research direction → L5 final validation) with binary YES/NO gates and backtracking; alternative approaches recorded in `ledger.jsonl` to prevent re-exploring dead ends.

The manuscript in this repository corresponds to the **iter9_polished** snapshot, taken on 2026-04-25T13:15Z after the L5 Pareto-frontier framing passed all six gates. Subsequent iterations (L5_YES_node005 through node014) refined the same line of inquiry into an AP-DNWF convex-blend architecture; those are out of scope for the present submission.

## AI tools used

| Agent | Model | Role |
|---|---|---|
| Worker | Claude Sonnet 4.6 | Primary author: code, experiments, figures, LaTeX |
| Judge  | Claude Sonnet 4.6 | Binary YES/NO verdicts; killer-gate enforcement |
| Director (Stage 1 only) | Claude Sonnet 4.6 | Research direction, novelty framing |
| Librarian (Stage 1 only) | Claude Sonnet 4.6 | Literature search and reference building |

## Agent workflow

```
Stage 1: Director → Librarian → 20 × (Worker → Judge)
Stage 2: Worker → Judge → (YES: deeper / NO: backtrack)
```

All transitions are logged in `ledger.jsonl` of the parent paper-factory-lean project.

## Paper type

Methods paper: theoretical contribution (separation-point monotonicity lemma) combined with a controlled within-protocol comparison of three nested wall-function formulations (Depth 0 / 1 / 2) on a single 706-profile DNS dataset.

## Human decisions

All significant human interventions — direction pivots, killer-gate overrides, decisions to keep / discard a leaf node — are logged in `human-decisions/decisions.md`. Notable items include the decision (2026-04-15) to scope the paper to a-priori evaluation only, with a-posteriori coupling deferred to a follow-up paper, and the decision (2026-04-23) to frame the contribution as a Pareto frontier rather than a single-best-model claim once the L4 multi-seed sweep showed no formulation dominated across all five regime bands.

## AI session logs

Full agent session logs are stored in `ai-sessions/`. Per AIDER's open-process policy these are exact transcripts (commands, prompts, outputs) with no editing other than redaction of one external API key. The original raw logs are archived in the parent paper-factory-lean repository under `projects/neural_ode_wall_function/logs/`.
