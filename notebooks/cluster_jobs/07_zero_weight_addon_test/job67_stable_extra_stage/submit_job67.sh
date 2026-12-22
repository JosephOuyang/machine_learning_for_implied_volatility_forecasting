#!/bin/bash
# ============================================================================
# Job 67 submit script: 8 array tasks = 4 arms (ctrlcont, placebo, cnn, cnnrv) x 2 configurations.
# ============================================================================
#SBATCH --job-name=job67_stable_extra
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-7
#SBATCH --output=job67_%A_%a.out
#SBATCH --error=job67_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 67: the professor's warm start (as in Job 66) with an extra stage built to be stable, so IS is not pushed up by training noise:
#   full-batch (exact) gradient steps, dropout OFF in the extra stage, and a small learning rate. NO keep-best: the reported IS/OOS is
#   exactly what the training did (the same numbers are also stored as curve_raw). Add --keep-best to the python call below to also
#   force IS <= control by construction.
# Reuses the control weights that Job 66 already saved (folder projects/default/66, passed with --weights-from), so Job 66's
# control subjobs (0-2) must have finished.
# 8 subjobs = 4 arms x 2 configs:  ctrlcont (control continued, NO new columns), placebo, cnn, cnnrv.
# Decode: arm (slow), config (fast).  Results go to projects/default/67.
# NOTE: with full batch, one "epoch" is ONE gradient step, so EXTRA below is a number of STEPS.
ARMS=(ctrlcont placebo cnn cnnrv)
CONFIGS=("16,8:0.02:50" "128,64,32,16:0.02:50")     # "hidden:dropout:control_epochs"; add "128,64,32,16:0.1:50" and set --array=0-11 to include p=0.1
EXTRA=2000         # full-batch steps in the extra stage
EVAL_EVERY=250
EXTRA_LR=1e-4
SEED=42

N_CFG=${#CONFIGS[@]}
ARM=${ARMS[$(( SLURM_ARRAY_TASK_ID / N_CFG ))]}
IFS=: read -r HIDDEN DROPOUT EPOCHS <<< "${CONFIGS[$(( SLURM_ARRAY_TASK_ID % N_CFG ))]}"
PROJ=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default
PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
WEIGHTS_DIR=$PROJ/66      # Job 66's saved control weights
OUT_DIR=$PROJ/67          # this job's scripts and results
mkdir -p "$OUT_DIR"; cd "$OUT_DIR"
for f in "$OUT_DIR/jiang_common.py" "$OUT_DIR/run_job67_stable_extra.py" "$PROJ/54/amer_with_cnn_features.csv" "$PROJ/55/amer_with_cnn_rv_features.csv"; do
    [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
W="$WEIGHTS_DIR/ctrl_weights_h${HIDDEN//,/-}_do${DROPOUT}_ep${EPOCHS}_s${SEED}"
[ -d "$W" ] || { echo "ERROR: control weights not found: $W (Job 66's control subjobs must finish first)" >&2; exit 1; }

echo "arm=$ARM hidden=$HIDDEN dropout=$DROPOUT epochs=$EPOCHS  extra=$EXTRA steps (full batch, lr $EXTRA_LR, dropout off, no keep-best)  $(hostname)  $(date)"
"$PYTHON" -u run_job67_stable_extra.py --framework "$ARM" --outdir "$OUT_DIR" --weights-from "$WEIGHTS_DIR" \
    --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" --seed "$SEED" \
    --extra-epochs "$EXTRA" --eval-every "$EVAL_EVERY" \
    --extra-batch-size 0 --extra-lr "$EXTRA_LR" --extra-dropout-off
echo "done $(date)"
