# Code

Source code that produced the results in the paper.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10, PyTorch 2.1, torchdiffeq 0.2.3. GPU recommended for FormNEQ; all other paths run on CPU.

## Layout

| Directory | Purpose |
|---|---|
| `baselines/` | Spalding, Reichardt, Werner–Wengle, Musker; Duprat hybrid-scaling helper; unit tests |
| `models/` | DNCWF (Depth 1), FormNEQ Neural ODE (Depth 2), DNS data loader, AP-DNWF driver |
| `training/` | End-to-end training drivers and the Pareto-sweep aggregator |
| `analysis/` | Monotonicity-lemma check, per-regime RMSE, 5-seed bootstrap |
| `figures/` | Pareto-frontier and design-principles figure regeneration |
| `data_processing/` | Raw-to-tensor preprocessing for the eight upstream DNS sources |

## Random seeds

Five-seed sweep: `7, 13, 42, 99, 2024`. Single-seed FormNEQ: `42`. Each training script accepts `--seed <int>`.

## Reproduce

`bash ../results/reproduce.sh` from the repository root. See `../REPRODUCIBILITY.md` for what fixture-mode covers vs. full-GPU reproduction.

## GPU runtimes (reference configuration, single A100)

- DNCWF training: ~25 min/seed
- FormNEQ training: ~6 h/seed
- 5-seed Pareto sweep: ~24 h total
