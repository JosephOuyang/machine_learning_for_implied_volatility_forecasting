#!/bin/bash
# ============================================================================
# Job 64 submit script: 40 array tasks = 4 arms x 2 settings x 5 seeds, CPU only.
# ============================================================================
#SBATCH --job-name=job64_seed_replication
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-39
#SBATCH --output=job64_%A_%a.out
#SBATCH --error=job64_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 64: SEED REPLICATION of the Job 63 comparison (control / placebo / + CNN / + CNN+RV).
# Goal: judge treatment-minus-control against run-to-run noise. Each (config, arm) is re-run
# with 5 new TRAINING seeds (43-47). The original runs used seed 42 (files WITHOUT an _s tag),
# so together you get 6 replicates per cell. Seeds change weight init and per-day shuffling;
# for the placebo arm the same seed also redraws the noise columns.
#
# Grid (4 arms x 2 configs x 5 seeds = 40 subjobs, array 0-39):
#   arms    : control placebo cnn cnnrv
#   configs : (128,64,32,16) p=0.1 e50   -- the only cell where CNN beat control in Job 63
#             (16,8)         p=0.02 e50  -- a cell with a good control (OOS ~2.1)
#   seeds   : 43 44 45 46 47
# Decode order (slowest -> fastest): arm, config, seed. Edit the arrays to trim/expand and keep
# --array equal to N_ARMS * N_CFG * N_SEED - 1.
#
# CPU only (limited shared GPU pool; sequential batch_size=32 gains little on GPU).
# Runtime: ~1-1.5 hr per 50-epoch subjob (wide net maybe a bit more).
# Resume-safe: resubmitting the same array index resumes from its checkpoint
# (checkpoint names carry arch, epochs, dropout AND seed, so replicates never collide).

ARMS=(control placebo cnn cnnrv)
# "hidden_sizes:dropout:epochs"
CONFIGS=("128,64,32,16:0.1:50" "16,8:0.02:50")
SEEDS=(43 44 45 46 47)

N_ARM=${#ARMS[@]}
N_CFG=${#CONFIGS[@]}
N_SEED=${#SEEDS[@]}
N_TOTAL=$(( N_ARM * N_CFG * N_SEED ))
if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_TOTAL" ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID out of range (0-$((N_TOTAL - 1)))." >&2
    exit 1
fi

PER_ARM=$(( N_CFG * N_SEED ))
ARM_IDX=$(( SLURM_ARRAY_TASK_ID / PER_ARM ))
REM=$(( SLURM_ARRAY_TASK_ID % PER_ARM ))
CFG_IDX=$(( REM / N_SEED ))
SEED_IDX=$(( REM % N_SEED ))

ARM=${ARMS[$ARM_IDX]}
CFG=${CONFIGS[$CFG_IDX]}
SEED=${SEEDS[$SEED_IDX]}
IFS=: read -r HIDDEN DROPOUT EPOCHS <<< "$CFG"

PROJ=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default
BASE_DATA=/home/export/calebouy/ondemand/data/amer_with_labels.csv   # *** EDIT if elsewhere ***
PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=$PROJ/64
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

for f in "$OUT_DIR/jiang_common.py" "$OUT_DIR/run_job64_seed_replication.py" "$BASE_DATA" \
         "$PROJ/54/amer_with_cnn_features.csv" "$PROJ/55/amer_with_cnn_rv_features.csv"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: expected file not found: $f" >&2
        exit 1
    fi
done

echo "Array task $SLURM_ARRAY_TASK_ID -> arm=$ARM hidden=$HIDDEN dropout=$DROPOUT epochs=$EPOCHS seed=$SEED"
echo "Node: $(hostname)   Start: $(date)"
"$PYTHON" -c "import torch, pandas; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

"$PYTHON" -u run_job64_seed_replication.py \
    --framework "$ARM" \
    --outdir "$OUT_DIR" \
    --hidden "$HIDDEN" \
    --dropout "$DROPOUT" \
    --epochs "$EPOCHS" \
    --seed "$SEED"

echo "End: $(date)"
echo "Job 64 (task $SLURM_ARRAY_TASK_ID, $ARM, $HIDDEN, p=$DROPOUT, seed=$SEED) done."
