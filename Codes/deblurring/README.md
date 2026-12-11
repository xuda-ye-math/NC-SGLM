# Robust Bayesian image deblurring

This directory is the production package for the Bayesian image deblurring experiment (Section 5.4 of the paper). It contains the numerical kernel, the NUTS reference and stochastic-gradient samplers, the source photograph (`data/camera_original.npy`), the reported summary tables and figures (`outputs/results/`), metric calculation, and plotting code.

## Included experiment

The target is a robust 64 by 64 grayscale deblurring posterior with four observations. All four stochastic-gradient methods use the same fixed MAP-Hessian preconditioner and the same initial state.

| Setting | Value |
|---|---:|
| dimension | 4,096 |
| likelihood terms | 16,384 |
| step size h | 0.05 |
| chains per method | 20 |
| burn-in updates | 1,000 |
| retained updates per chain | 4,000,000 |
| component gradients per update | 4,096 |
| recorded physical times Nh | 500, 1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k |
| NUTS reference | 4 chains, 5,000 warm-up, 200,000 retained draws per chain |

CC-SGLM uses two batches of 2,048 terms in each update. SGLM, CC-SGLD, and SGLD use one batch of 4,096 terms. The random seeds and all remaining settings are in `config.yaml`.

## Environment

Create the locked environment with

```bash
conda env create -f environment.yml
conda activate xuda-deblurring
```

The NUTS reference requires the pinned JAX/NumPyro versions in this environment. The four stochastic-gradient methods use NumPy/SciPy CPU code.

## Reproduce the reported tables and figures

The generated target (`outputs/prepared/`), NUTS reference run (`outputs/reference_run/`), and four-method sampling summaries (`outputs/formal_sampling/`, ~128 MiB) are omitted from the repository to keep it lightweight. To regenerate all outputs from scratch:

```bash
python scripts/01_prepare.py
pytest -q
python scripts/02_reference.py
```

If the reference run reaches its wall-time limit before 200,000 retained draws per chain, repeat `python scripts/02_reference.py --resume` until it completes. Before running the remaining commands, check that `outputs/reference_run/snapshots/draws_000200000/reference_diagnostics.json` reports `paper_scale_adequate: true`. The analysis reads this snapshot directly; no files need to be copied.

```bash
python scripts/03_formal_sampling.py --mode formal --method all --workers 10 --output outputs/formal_sampling
python scripts/04_analyze.py
python scripts/05_plot.py
```

`01_prepare.py` deterministically builds the target and fixed MAP-Hessian preconditioner. `04_analyze.py` regenerates `outputs/results/metrics.csv`, `metrics.json`, and `accuracy_curves.csv` (the reported versions are included in `outputs/results/`). `05_plot.py` regenerates both paper figures in PDF, PNG, and SVG.

The final values are

| Method | Expectation MSE | Variance RMS error (%) | Time per chain (min) |
|---|---:|---:|---:|
| CC-SGLM | 5.3478e-6 | 0.9781 | 96.5 |
| SGLM | 5.0150e-5 | 2.7429 | 84.9 |
| CC-SGLD | 4.3114e-5 | 2.6685 | 94.7 |
| SGLD | 1.6817e-4 | 5.1776 | 77.5 |

The CC times are complete measured elapsed times. The SGLD and SGLM values use the measured common-prefix rates: (65 + 50/60) x 4.0/3.4 = 77.45 min and (65 + 50/60) x 4.0/3.1 = 84.95 min. A time is the elapsed time for one chain under the original allocation of ten CPU workers with two chains per worker; it is not a sum over chains.

## Rerun the four methods

A quick execution test is

```bash
python scripts/03_formal_sampling.py \
  --mode smoke \
  --method CC-SGLM \
  --output outputs/smoke
```

A full run is

```bash
python scripts/03_formal_sampling.py \
  --mode formal \
  --method all \
  --workers 10 \
  --output outputs/formal_sampling_new
```

Use `--cpu-list` to pin one logical CPU per worker. The formal runner checkpoints every 100,000 retained updates. If a run stops, repeat the command with `--resume`. Each final `group_*.summary.npz` contains two chains' final pixel moments, 32 observable means, all nine accuracy snapshots, block averages, and final sampler states.

## Rerun or extend the NUTS reference

The reference runner commits one 2,000-draw-per-chain transaction at a time. Its state and every committed chunk are sufficient for exact continuation:

```bash
python scripts/02_reference.py --output /path/to/reference_run
python scripts/02_reference.py --output /path/to/reference_run --resume
python scripts/04_analyze.py --reference-run /path/to/reference_run
```

The default wall budget is six hours per invocation and the default stopping point is 200,000 retained draws per chain. A termination signal is handled after the current transaction is committed. Prefix summaries and diagnostic criteria are written below `snapshots/draws_*`.

For the reported tables, `04_analyze.py` reads `reference_summary.npz` and `reference_diagnostics.json` from `snapshots/draws_000200000/` under the selected run directory. It uses that snapshot even if the run was extended beyond 200,000 draws. The compact summary contains the reference pixel means and variances, the 32 reference expectations, their MCSEs, and 16 replicate summaries. Neither the reference run nor its snapshots are included in the repository.

## Data and code map

- `data/camera_original.npy`: frozen source photograph.
- `deblurring/core.py`: posterior, observables, CC-SGLM/CC-SGLD/SGLM/SGLD updates, and reference-only Stein estimators.
- `deblurring/target.py`: deterministic target and fixed preconditioner construction.
- `deblurring/reference.py`: NUTS potential and reference diagnostics.
- `scripts/01_prepare.py`: rebuild and verify the target.
- `scripts/02_reference.py`: transactional, resumable CPU NUTS.
- `scripts/03_formal_sampling.py`: four-method CPU sampler with checkpoints.
- `scripts/04_analyze.py`: reported metrics and all curve points.
- `scripts/05_plot.py`: the task illustration and accuracy figure.
- `outputs/results`: reported tables, curves, and figures.

The generated sampling outputs (`outputs/prepared/`, `outputs/reference_run/`, and `outputs/formal_sampling/`) are excluded from the repository; the scripts above regenerate them.
