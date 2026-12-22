#!/bin/bash
# ============================================================================
# Job 58 submit script: 32 array tasks = 2 frameworks x 4 epoch counts x 4 dropout levels, CPU only.
# ============================================================================
#SBATCH --job-name=job58_epoch_dropout_sweep
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-31
#SBATCH --output=job58_%A_%a.out
#SBATCH --error=job58_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
set -euo pipefail

# Job 58: epoch-count x dropout sweep on the CONTROL (HestonFeature) and
# PLACEBO (HestonPlusPlacebo) frameworks -- Prof. Schafer's prescribed next
# step: simplify/regularize BOTH until their OOS performance is comparable,
# THEN return to the real CNN-feature frameworks (Job 56).
#
# SAME (epochs, dropout) grid applied to both frameworks, as a matched
# design:
#   epochs  in {100, 200, 400, 800}
#   dropout in {0.0, 0.02, 0.05, 0.1}
#   framework in {control, placebo}
#   -> 4 x 4 x 2 = 32 subjobs (array indices 0-31).
#
# CPU-ONLY ON PURPOSE (explicit instruction): the cluster has a limited
# shared GPU pool, and for this sequential (1-day-at-a-time, batch_size=32)
# training loop a GPU gives only ~2.5x per-epoch speedup here (not 10x+ --
# measured directly: Job 57's 800-epoch CPU run vs. a comparable complex-
# architecture GPU run), because the ~1,900-day loop is inherently serial
# and each batch is tiny, so kernel-launch overhead dominates on GPU. Not
# requesting a GPU here leaves the shared pool free for jobs that actually
# benefit from it. No --gres=gpu line, matching Job 56/57's convention.
#
# *** WALL-TIME / CLUSTER-TIME WARNING ***
# Each subjob's run time scales roughly linearly with its epoch count.
# Job 57's single 800-epoch CPU run (hidden=128,64,32,16, in_dim=9) took
# ~15-24 hours depending on node load. Scaling that down linearly:
#   100 epochs ~ 2-3 hr   200 epochs ~ 4-6 hr
#   400 epochs ~ 8-12 hr  800 epochs ~ 15-24 hr
# With 8 subjobs at each epoch level (4 dropout values x 2 frameworks),
# the FULL grid is a large cluster-time commitment (roughly 200-350
# CPU-core-hours in total, spread across 32 independent array tasks, each
# well under the 48hr --time limit individually). If that is more than
# you want to commit at once, trim EPOCHS_GRID and/or DROPOUT_GRID below
# and resubmit -- each subjob is independent and writes its own
# per-grid-cell output files, so a partial grid is still fully usable.
#
# Resume-safe: if a subjob dies or times out, resubmitting the SAME array
# index resumes that (framework, epochs, dropout) cell from its last
# checkpoint (jiang_common's existing 10-day checkpoint cadence) rather
# than restarting from day 0.

# ---- the grid (edit here to trim/expand) ----
EPOCHS_GRID=(100 200 400 800)
DROPOUT_GRID=(0.0 0.02 0.05 0.1)
FRAMEWORKS=(control placebo)

N_EPOCHS_VALS=${#EPOCHS_GRID[@]}
N_DROPOUT_VALS=${#DROPOUT_GRID[@]}
N_FRAMEWORKS=${#FRAMEWORKS[@]}
N_TOTAL=$((N_EPOCHS_VALS * N_DROPOUT_VALS * N_FRAMEWORKS))

if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_TOTAL" ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID out of range (grid has $N_TOTAL cells, 0-$((N_TOTAL - 1)))." >&2
    exit 1
fi

# Decode the flat array index -> (framework, epochs, dropout).
# Layout: framework is the slowest-varying axis, then epochs, then dropout.
#   idx = fw_idx * (N_EPOCHS_VALS * N_DROPOUT_VALS) + ep_idx * N_DROPOUT_VALS + do_idx
CELLS_PER_FW=$((N_EPOCHS_VALS * N_DROPOUT_VALS))
FW_IDX=$((SLURM_ARRAY_TASK_ID / CELLS_PER_FW))
REM=$((SLURM_ARRAY_TASK_ID % CELLS_PER_FW))
EP_IDX=$((REM / N_DROPOUT_VALS))
DO_IDX=$((REM % N_DROPOUT_VALS))

FRAMEWORK=${FRAMEWORKS[$FW_IDX]}
EPOCHS=${EPOCHS_GRID[$EP_IDX]}
DROPOUT=${DROPOUT_GRID[$DO_IDX]}

# *** EDIT DATA BELOW if amer_with_labels.csv is not at this path ***
DATA=/home/export/calebouy/ondemand/data/amer_with_labels.csv

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/58
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

for f in "$OUT_DIR/jiang_common.py" "$OUT_DIR/run_job58_epoch_dropout_sweep.py" "$DATA"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: expected file not found: $f" >&2
        exit 1
    fi
done

echo "Array task $SLURM_ARRAY_TASK_ID -> framework=$FRAMEWORK  epochs=$EPOCHS  dropout=$DROPOUT"
echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
"$PYTHON" -c "import torch, pandas; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

"$PYTHON" -u run_job58_epoch_dropout_sweep.py \
    --framework "$FRAMEWORK" \
    --data "$DATA" \
    --outdir "$OUT_DIR" \
    --hidden 128,64,32,16 \
    --dropout "$DROPOUT" \
    --epochs "$EPOCHS" \
    --seed 42

echo "End: $(date)"
echo "Job 58 (task $SLURM_ARRAY_TASK_ID, framework=$FRAMEWORK epochs=$EPOCHS dropout=$DROPOUT) done."
