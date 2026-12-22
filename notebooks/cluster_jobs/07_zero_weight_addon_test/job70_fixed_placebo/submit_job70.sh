#!/bin/bash
# ============================================================================
# Job 70 submit script: 14 array tasks = 2 arms (placebo, cnn) x 7 configurations; reads saved control weights.
# ============================================================================
#SBATCH --job-name=job70_fixed_placebo
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-13
#SBATCH --output=job70_%A_%a.out
#SBATCH --error=job70_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 70: the fixed-placebo check. Re-runs the placebo and CNN arms of Jobs 68/69 (same settings, seed 42, +25 ... +500 full-batch steps,
# dropout off, lr 1e-4) and, at every checkpoint, ALSO scores OOS with day t's new-column values placed in the day t+5 rows
# ("oos_fixed"), and records the size of the weights on the new columns ("wnorm"). No control re-runs: it reads the saved control weights.
# CONFIGS = "hidden:dropout:weights_source" (66 = Job 66 weights, 69 = Job 69 weights).
CONFIGS=("128,64,32,16:0.02:66" "16,8:0.02:66" "128,64,32,16:0.1:66" "128,64,32,16:0.05:69" "256,128,64,32:0.02:69" "256,128,64,32:0.1:69" "64,32,16:0.1:69")
ARMS=(placebo cnn)
EPOCHS=50
EXTRA=500
EVAL_EVERY=25
EXTRA_LR=1e-4
SEED=42

TASKS=()
for a in "${ARMS[@]}"; do for c in "${CONFIGS[@]}"; do TASKS+=("$a|$c"); done; done
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#TASKS[@]}" ]; then echo "ERROR: task id out of range (0-$(( ${#TASKS[@]} - 1 )))" >&2; exit 1; fi
IFS='|' read -r ROLE CFG <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
IFS=: read -r HIDDEN DROPOUT WSRC <<< "$CFG"

PROJ=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default
PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=$PROJ/70
WEIGHTS_DIR=$PROJ/$WSRC
mkdir -p "$OUT_DIR"; cd "$OUT_DIR"
for f in "$OUT_DIR/jiang_common.py" "$OUT_DIR/run_job70_fixed_placebo.py" "$PROJ/54/amer_with_cnn_features.csv"; do
    [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
KEY="h${HIDDEN//,/-}_do${DROPOUT}_ep${EPOCHS}_s${SEED}"
[ -d "$WEIGHTS_DIR/ctrl_weights_$KEY" ] || { echo "ERROR: control weights not found: $WEIGHTS_DIR/ctrl_weights_$KEY" >&2; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: $ROLE  hidden=$HIDDEN dropout=$DROPOUT weights=$WSRC   $(hostname)  $(date)"

"$PYTHON" -u run_job70_fixed_placebo.py --framework "$ROLE" --outdir "$OUT_DIR" --weights-from "$WEIGHTS_DIR" \
    --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" --seed "$SEED" \
    --extra-epochs "$EXTRA" --eval-every "$EVAL_EVERY" \
    --extra-batch-size 0 --extra-lr "$EXTRA_LR" --extra-dropout-off
echo "done $(date)"
