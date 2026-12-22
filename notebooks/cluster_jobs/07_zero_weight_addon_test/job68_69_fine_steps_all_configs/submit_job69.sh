#!/bin/bash
# ============================================================================
# Job 69 submit script: 24 array tasks. First reruns the control for the 4 configurations without
# saved weights; then 4 arms x 5 configurations, each waiting for its control.
# ============================================================================
#SBATCH --job-name=job69_stable_extra
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-23
#SBATCH --output=job69_%A_%a.out
#SBATCH --error=job69_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 69: the Job 67 experiment (warm start from the control's day-t weights, then a stable full-batch extra stage: dropout off,
# lr 1e-4) with checkpoints every 25 steps up to +500, seed 42. Four arms per config: ctrlcont (control continued, no new columns),
# placebo, cnn, cnnrv.
# CONFIGS = "hidden:dropout:weights_source". weights_source 66 = reuse the control weights Job 66 already saved;
# 69 = this job first re-runs the 50-epoch control (saving its per-day weights), and the arms for that config wait for it.
# Tasks: first any controls that must be re-run, then every arm x config. Resume-safe.
CONFIGS=("128,64,32,16:0.1:66" "128,64,32,16:0.05:69" "256,128,64,32:0.02:69" "256,128,64,32:0.1:69" "64,32,16:0.1:69")
ARMS=(ctrlcont placebo cnn cnnrv)
EPOCHS=50
EXTRA=500
EVAL_EVERY=25
EXTRA_LR=1e-4
SEED=42
MAX_WAIT_HR=24

TASKS=()
for c in "${CONFIGS[@]}"; do [[ "$c" == *:69 ]] && TASKS+=("control|$c"); done
for a in "${ARMS[@]}"; do for c in "${CONFIGS[@]}"; do TASKS+=("$a|$c"); done; done
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#TASKS[@]}" ]; then echo "ERROR: task id out of range (0-$(( ${#TASKS[@]} - 1 )))" >&2; exit 1; fi
IFS='|' read -r ROLE CFG <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
IFS=: read -r HIDDEN DROPOUT WSRC <<< "$CFG"

PROJ=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default
PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=$PROJ/69
WEIGHTS_DIR=$PROJ/$WSRC
mkdir -p "$OUT_DIR"; cd "$OUT_DIR"
for f in "$OUT_DIR/jiang_common.py" "$OUT_DIR/run_job69_stable_extra.py" "$PROJ/54/amer_with_cnn_features.csv" "$PROJ/55/amer_with_cnn_rv_features.csv"; do
    [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
KEY="h${HIDDEN//,/-}_do${DROPOUT}_ep${EPOCHS}_s${SEED}"
echo "task $SLURM_ARRAY_TASK_ID: $ROLE  hidden=$HIDDEN dropout=$DROPOUT weights=$WSRC   $(hostname)  $(date)"

if [ "$ROLE" = control ]; then
    rm -f "$OUT_DIR/ctrl_FAILED_$KEY"
    if "$PYTHON" -u run_job69_stable_extra.py --framework control --outdir "$OUT_DIR" --hidden "$HIDDEN" --dropout "$DROPOUT" \
            --epochs "$EPOCHS" --seed "$SEED"; then
        touch "$OUT_DIR/ctrl_done_$KEY"; echo "control done $(date)"
    else
        touch "$OUT_DIR/ctrl_FAILED_$KEY"; echo "control FAILED" >&2; exit 1
    fi
else
    if [ "$WSRC" = "69" ]; then
        waited=0
        until [ -f "$OUT_DIR/ctrl_done_$KEY" ]; do
            [ -f "$OUT_DIR/ctrl_FAILED_$KEY" ] && { echo "ERROR: its control failed" >&2; exit 1; }
            [ "$waited" -ge $(( MAX_WAIT_HR * 3600 )) ] && { echo "ERROR: control not finished after ${MAX_WAIT_HR}h" >&2; exit 1; }
            sleep 120; waited=$(( waited + 120 ))
        done
        echo "control finished; starting $ROLE   $(date)"
    fi
    [ -d "$WEIGHTS_DIR/ctrl_weights_$KEY" ] || { echo "ERROR: control weights not found: $WEIGHTS_DIR/ctrl_weights_$KEY" >&2; exit 1; }
    "$PYTHON" -u run_job69_stable_extra.py --framework "$ROLE" --outdir "$OUT_DIR" --weights-from "$WEIGHTS_DIR" \
        --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" --seed "$SEED" \
        --extra-epochs "$EXTRA" --eval-every "$EVAL_EVERY" \
        --extra-batch-size 0 --extra-lr "$EXTRA_LR" --extra-dropout-off
    echo "done $(date)"
fi
