# Reproducibility Checklist

## Code
- [x] All source code in `code/` (23 files: baselines, models, training, analysis, figures)
- [x] `code/requirements.txt` pins Python 3.10 + PyTorch 2.1 + torchdiffeq 0.2.3
- [x] `code/README.md` documents setup and the random seeds (7, 13, 42, 99, 2024)
- [x] Code runs on a clean environment: `bash results/reproduce.sh` returns PASS in fixture mode

## Data
- [x] Eight upstream DNS sources documented in `data/SOURCES.md` (citation + license + download URL)
- [x] Synthetic fixture `data/fixtures/synth_64x3.npz` ships in-repo for the smoke test
- [x] Bundling script `code/data_processing/bundle_dns_profiles.py` reproduces the 706-profile training tensor; full bundled tensor not redistributed because upstream licenses prefer direct fetch (~2.1 GB compressed)

## Results
- [x] `results/reproduce.sh` exists; verified locally on 2026-05-26 and via AIDER CI run #26450907000
- [x] Random seeds fixed and listed in `code/README.md`
- [x] Honest scope statements: see `process-log/SCOPE_NOTES.md`

## Process Log
- [x] `process-log/README.md` describes the paper-factory-lean workflow
- [x] AI tools disclosed: Claude Sonnet 4.6 across Worker / Judge / Statistician / Editor / Illustrator / Director / Librarian roles
- [x] AI session extracts in `process-log/ai-sessions/`
- [x] Seven human decisions in `process-log/human-decisions/decisions.md`

## Licensing
- [x] Paper + data fixtures: CC-BY 4.0
- [x] Code: MIT
- [x] Upstream DNS licenses documented in `data/SOURCES.md`

## Reference integrity
33 bib entries, all Crossref-verified pre-submission. Six entries corrected; audit log in `process-log/human-decisions/decisions.md` entry 2026-05-26 14:10Z.
