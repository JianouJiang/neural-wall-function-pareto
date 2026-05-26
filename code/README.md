# Code — Neural Wall Function Pareto Frontier

Source code that produced the results in the paper *"A Pareto frontier between equilibrium fidelity and reversed-flow sign accuracy in neural wall function formulations"*.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-enabled GPU is recommended for FormNEQ training (Depth 2 Neural ODE). All other paths run on CPU. We used Python 3.10, PyTorch 2.1, and `torchdiffeq` 0.2.3.

## Directory layout

| Directory | Purpose |
|---|---|
| `baselines/`   | Closed-form Depth 0 wall functions: Spalding 1961, Reichardt 1951, Werner & Wengle 1993, Musker 1979, plus the Duprat 2011 hybrid scaling helper. Includes unit tests. |
| `models/`      | Depth 1 (DNCWF) and Depth 2 (FormNEQ Neural ODE) model definitions, DNS data loader, profile assembler, and the AP-DNWF training driver `train_ap_dnwf.py` used by `run_pl_training.py`. |
| `training/`    | End-to-end training drivers: `train_gr_dnwf.py` (geometry-randomised DNCWF), `train_wgsc.py` (weighted geometry/scale ablation), `run_pl_training.py` (per-leaf-node Pareto run), `compile_pareto.py` (sweep aggregator). |
| `analysis/`    | Post-training analysis: `compile_l2_theorem_validation.py` (monotonicity lemma check), `analyze_l3_statistics.py` (per-regime RMSE / sign-accuracy), `compute_statistics.py` (5-seed bootstrap). |
| `figures/`     | Figure regeneration scripts: `plot_pareto_frontier.py` reproduces Figure 8; `plot_pareto_cps.py` reproduces Figure 7 design-principles panel. |
| `data_processing/` | Raw-to-tensor preprocessing for DNS datasets (Lee–Moser channel, Breuer periodic hill, Le–Moin–Kim BFS, Greenblatt NASA hump). |

## Random seeds

All learned formulations were trained with `torch.manual_seed(seed)` / `numpy.random.seed(seed)`. The five seeds reported in the paper are `7, 13, 42, 99, 2024`. The single-seed FormNEQ a-posteriori result uses seed 42. Each training script accepts `--seed <int>` as a command-line argument.

## Reproducing the paper end-to-end

The single-command path is `bash ../results/reproduce.sh` from the repository root. See `../REPRODUCIBILITY.md` for the AIDER checklist and the honest scope of what `reproduce.sh` verifies versus what requires re-running the full multi-day training sweep.

## Notes

- This is research code from the `paper-factory-lean` development pipeline. The exact file tree at the time of the iter9 manuscript snapshot is preserved in the public `paper-factory-lean` history; the files here are the minimal subset needed to retrace the Depth 0 / 1 / 2 comparison reported in the paper.
- The Depth 0 algebraic baselines (`baselines/spalding.py`, `baselines/duprat_gray.py`) carry their own unit tests; run `pytest baselines/` to verify the Spalding implicit solve agrees with tabulated values to machine precision.
- GPU training time at the reported configuration: ~25 min/seed for DNCWF, ~6 h/seed for FormNEQ on a single A100.
