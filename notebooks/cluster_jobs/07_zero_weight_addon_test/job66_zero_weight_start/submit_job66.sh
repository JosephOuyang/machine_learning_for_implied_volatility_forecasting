#!/bin/bash
# ============================================================================
# Job 66 submit script: 12 array tasks. Tasks 0-2 rerun the control for 3 configurations and save
# its daily weights; tasks 3-11 (3 arms x 3 configurations) wait for their control, then run.
# ============================================================================
#SBATCH --job-name=job66_warmstart
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-11
#SBATCH --output=job66_%A_%a.out
#SBATCH --error=job66_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 66: WARM-START experiment (professor's proposal, applied per trading day). Submit ONCE:  sbatch submit_job66.sh
#
# 12 subjobs (array 0-11):
#   0-2   CONTROL, one per config: 50-epoch control (seed 42) that SAVES its final weights for every trading day.
#   3-11  TREATMENT arms (placebo, cnn, cnnrv) x 3 configs. Each one waits (sleeping) until its config's control has
#         finished, then starts every day from the control's day-t weights, new input columns = 0, and trains EXTRA more epochs.
# Decode: tasks 0-2 -> config = id.   tasks 3-11 -> t = id-3, arm = t / N_CFG, config = t % N_CFG.
# Resume-safe: resubmitting an index resumes (control from its last saved day, arms from partial_*.jsonl).
# If a control subjob fails, its waiting arms exit with an error instead of waiting forever.

CONFIGS=("128,64,32,16:0.02:50" "16,8:0.02:50" "128,64,32,16:0.1:50")   # "hidden:dropout:control_epochs"
ARMS=(placebo cnn cnnrv)
EXTRA=100          # extra epochs for the arms, on top of the control's 50 (total 150). IS/OOS is also logged every EVAL_EVERY.
EVAL_EVERY=25
SEED=42
MAX_WAIT_HR=24     # how long an arm waits for its control before giving up

N_CFG=${#CONFIGS[@]}
N_TOTAL=$(( N_CFG + ${#ARMS[@]} * N_CFG ))
ID=$SLURM_ARRAY_TASK_ID
if [ "$ID" -ge "$N_TOTAL" ]; then echo "ERROR: task id $ID out of range (0-$((N_TOTAL - 1)))" >&2; exit 1; fi

if [ "$ID" -lt "$N_CFG" ]; then ROLE=control; CFG_IDX=$ID; ARM=control
else T=$(( ID - N_CFG )); ROLE=arm; ARM=${ARMS[$(( T / N_CFG ))]}; CFG_IDX=$(( T % N_CFG )); fi
IFS=: read -r HIDDEN DROPOUT EPOCHS <<< "${CONFIGS[$CFG_IDX]}"

PROJ=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default
PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=$PROJ/66
mkdir -p "$OUT_DIR"; cd "$OUT_DIR"
for f in "$OUT_DIR/jiang_common.py" "$OUT_DIR/run_job66_warmstart.py" "$PROJ/54/amer_with_cnn_features.csv" \
         "$PROJ/55/amer_with_cnn_rv_features.csv" /home/export/calebouy/ondemand/data/amer_with_labels.csv; do
    [ -f "$f" ] || { echo "ERROR: expected file not found: $f" >&2; exit 1; }
done

TAG="h${HIDDEN//,/-}_do${DROPOUT}_ep${EPOCHS}_s${SEED}"
DONE_FLAG="$OUT_DIR/ctrl_done_$TAG"; FAIL_FLAG="$OUT_DIR/ctrl_FAILED_$TAG"
echo "task $ID -> role=$ROLE arm=$ARM hidden=$HIDDEN dropout=$DROPOUT epochs=$EPOCHS extra=$EXTRA seed=$SEED   $(hostname)  $(date)"

if [ "$ROLE" = control ]; then
    rm -f "$FAIL_FLAG"
    if "$PYTHON" -u run_job66_warmstart.py --framework control --outdir "$OUT_DIR" \
            --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" --seed "$SEED"; then
        touch "$DONE_FLAG"; echo "control done $(date)"
    else
        touch "$FAIL_FLAG"; echo "control FAILED" >&2; exit 1
    fi
else
    waited=0
    until [ -f "$DONE_FLAG" ]; do
        [ -f "$FAIL_FLAG" ] && { echo "ERROR: the control for this config failed ($FAIL_FLAG)" >&2; exit 1; }
        [ "$waited" -ge $(( MAX_WAIT_HR * 3600 )) ] && { echo "ERROR: control not finished after ${MAX_WAIT_HR}h" >&2; exit 1; }
        sleep 120; waited=$(( waited + 120 ))
    done
    echo "control finished; starting $ARM   $(date)"
    "$PYTHON" -u run_job66_warmstart.py --framework "$ARM" --outdir "$OUT_DIR" \
        --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" \
        --extra-epochs "$EXTRA" --eval-every "$EVAL_EVERY" --seed "$SEED"
    echo "arm done $(date)"
fi
