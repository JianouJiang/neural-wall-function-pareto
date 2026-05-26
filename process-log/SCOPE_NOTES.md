# Honest scope statements

Per AIDER reviewer-guideline §3.2 (no oversell):

1. **`reproduce.sh` fixture-mode coverage.** The default run verifies that the Spalding Newton solver converges with monotonic y+ on five test points and that the synthetic fixture loads. **It does not regenerate the paper's headline numbers** — those require the 706-profile DNS tensor and a multi-day GPU sweep documented in `data/SOURCES.md`.

2. **Headline numbers were established on dedicated GPU infrastructure.** The paper's central claims (Depth-1 DNCWF 34% RMSE reduction over Spalding; Depth-2 FormNEQ 98.2% R5 sign accuracy; Newton inversion failure ≈42% / 0% on R4 cells) were established by training runs on a single A100 GPU. The model checkpoints (`code/models/results/*.pt` in the parent paper-factory-lean repo) are preserved so that the evaluation can be re-run without re-training; the Zenodo archive on acceptance will include them.

3. **A-priori scope only.** No a-posteriori coupling to a wall-modelled-LES solver is claimed in this paper; that work is in progress in a follow-up manuscript (the AP-DNWF line; see archived iterations `L5_YES_node005…node014` in the parent factory).

4. **Newton–Raphson failure surfaced into the abstract.** The deployment-mode inversion failure on R4 cells (0% convergence) is reported in the abstract, in §1, and in §6.4 — it is part of the paper's structural-Pareto-frontier argument, not hidden as a limitations footnote.
