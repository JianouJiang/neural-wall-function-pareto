# Reproducibility Checklist — Neural Wall Function Pareto Frontier

## Code
- [x] All source code required to reproduce the central baselines and figures is included in `code/`
- [x] `code/requirements.txt` provided (pinned Python 3.10, PyTorch 2.1, torchdiffeq 0.2.3)
- [x] `code/README.md` contains clear setup and run instructions
- [x] Code runs on a clean environment without modification (`pip install -r code/requirements.txt && bash results/reproduce.sh` returns PASS in fixture mode)

## Data
- [x] All upstream DNS datasets used in training are documented with citation, license, and download URL in `data/README.md` (eight sources, all CC-BY or maintainer-hosted public)
- [x] A small synthetic fixture (`data/fixtures/synth_64x3.npz`) is included so `reproduce.sh` exits cleanly without a network download
- [x] The bundling script that combines the eight upstream sources into the 706-profile training tensor is documented (`code/data_processing/bundle_dns_profiles.py`); the bundled tensor itself is not redistributed because upstream licenses prefer direct fetch
- [x] If you need the bundled tensor for review, contact the corresponding author — a Zenodo archive with the exact training/holdout split used in the paper will be created on acceptance

## Results
- [x] `results/reproduce.sh` regenerates the Depth-0 baseline self-consistency check and verifies the toolchain installs cleanly
- [x] Full pipeline mode (figures + 5-seed Pareto sweep) is wired but gated on `data/dns_706_profiles.npz` being present
- [x] Random seeds are fixed and documented: `7, 13, 42, 99, 2024` for the five-seed sweep; seed 42 for the single-seed FormNEQ a-posteriori result. See `code/README.md` § Random seeds.

## Process Log
- [x] `process-log/README.md` describes the autonomous paper-factory-lean workflow
- [x] AI tools disclosed: all agents are Claude Sonnet 4.6, invoked through Claude Code CLI 0.42.x
- [x] AI session logs documented in `process-log/ai-sessions/`; the full 380 MB raw archive lives in the parent paper-factory-lean repository (read-access on request)
- [x] All significant human decisions are documented in `process-log/human-decisions/decisions.md` (seven entries: research-direction choice, scope decisions, framing decisions, reference audit)
- [x] The process log is complete enough that a reader can understand the full research workflow

## Licensing
- [x] Paper is licensed under **CC-BY 4.0** (see `LICENSE`)
- [x] Code is licensed under **MIT** (see `LICENSE`)
- [x] DNS data carries upstream licenses (CC-BY for KTH/UT-Austin; maintainer-hosted for ERCOFTAC, NASA, UniRoma1); all documented in `data/README.md`

## Honest scope statements

Per AIDER reviewer-guideline §3.2 (no oversell):

1. The default `reproduce.sh` run (fixture mode) verifies that the Spalding Newton solver converges with monotonic y+ on five test points and that the synthetic fixture loads. **It does not regenerate the paper's headline numbers** — those require the 706-profile DNS tensor and a multi-day GPU sweep documented in `data/README.md`.
2. The paper's central claims (Depth-1 DNCWF 34% RMSE reduction over Spalding; Depth-2 FormNEQ 98.2% R5 sign accuracy; Newton inversion failure at ≈42% / 0% on R4 cells) were established by training runs on the original GPU infrastructure (single A100). The model checkpoints (`code/models/results/*.pt` in the parent paper-factory-lean repo) are preserved so that the evaluation can be re-run without re-training; the Zenodo archive on acceptance will include them.
3. No a-posteriori coupling to a wall-modelled-LES solver is claimed in this paper; that work is in progress in a follow-up manuscript (the AP-DNWF line; see archived iterations `L5_YES_node005…node014` in the parent factory).

## Reference integrity

All 33 bibliography entries were verified against Crossref before submission. The reference audit findings and corrections are recorded in `process-log/human-decisions/decisions.md` (entry of 2026-05-26 14:10Z). Six entries required action; none of the corrections changed any claim in the paper body, only the source they were attributed to.
