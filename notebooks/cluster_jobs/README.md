# Cluster jobs

From Week 17 on, training ran on CMU's Wright cluster (SLURM, submitted through Open OnDemand). This folder holds the job scripts that matter for the story in [`PROJECT_OVERVIEW.md`](../../PROJECT_OVERVIEW.md), grouped by phase, with comments added. **[`JOB_INDEX.md`](JOB_INDEX.md) lists all 70 jobs** in one table, including the ones not copied here.

The code in this folder is exactly what ran on the cluster. The only change is added `#` comments, so file paths still point to the cluster and the scripts will not run elsewhere without editing them.

## Phases

| Folder | Jobs | Overview section |
|---|---|---|
| `01_jiang_battery/` | 1–2 and the five-day batch | 3. Full replication on the cluster |
| `02_overfitting_study/` | Week 18–19 runs | 4. Overfitting study |
| `03_calibration_diagnostics/` | 13–15 | 5. The calibration problem |
| `04_surface_autoencoder/` | 16–20 | 6. Route 1: surface autoencoder |
| `05_cnn_param_recovery/` | 30, 38, 44, 50, 51, 54–55 | 7. Route 2: CNN on price history |
| `06_cnn_feature_ablation/` | 56, 57, 58, 63, 64 | 8. Do the CNN features help? |
| `07_zero_weight_addon_test/` | 66–70 | 8. The zero-weight add-on test |

Folders 01–04 are placeholders for now: their code is on the cluster and will be added later.

## What a job looks like

Each job ran from its own numbered folder on the cluster (`projects/default/<job number>/`) and usually has three files:

| File | Role |
|---|---|
| `submit.sh` or `submit_jobNN.sh` | The SLURM script: resources (CPUs, memory, time limit), the list of array tasks (one per framework, configuration or seed), and the command that runs the Python script. |
| `run_jobNN_*.py` or `train_jobNN_*.py` | The experiment itself. |
| `jiang_common.py` | The shared library for the forecasting experiments: the network (`JiangNN`), the training loop, the sequential day-by-day protocol, the forecast horizons and the RMSE calculations. Each job folder carried its own copy because the cluster runs each job from its own folder. |

**Forecasting jobs** (the replication, the ablations, the zero-weight test) all route through `jiang_common.run_framework()` or reuse its pieces, and write:
- `results_<framework>.json`: daily in-sample and out-of-sample RMSE, plus the means
- `table6_<framework>.json`: out-of-sample RMSE by call/put and moneyness bucket, as in Jiang Table 6

**CNN training jobs** (Jobs 21–60) train on simulated Heston paths and write the trained model, training curves, per-parameter test RMSE and a sample of predictions.

## Naming note

In Jobs 21–30 some file names contain "week" (for example `train_week23_param_net.py`). That number is the **job** number, not the calendar week.
