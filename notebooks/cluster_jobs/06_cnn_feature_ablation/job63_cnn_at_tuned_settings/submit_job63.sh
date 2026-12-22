#!/bin/bash
# ============================================================================
# Job 63 submit script: 12 array tasks = 2 CNN arms x 6 settings (CONFIGS = network:dropout:epochs).
# ============================================================================
#SBATCH --job-name=job63_compressed_features_tuned
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-11
#SBATCH --output=job63_%A_%a.out
#SBATCH --error=job63_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 63: TREATMENT arms (real compressed CNN / CNN+RV features) at the settings
# tuned in Jobs 58/61/62. Control and placebo already exist at these cells, so
# every arm is compared at the SAME (architecture, epochs, dropout), same seed.
#
# Six configs, each run with BOTH feature sets -> 6 x 2 = 12 subjobs. Four are
# OBJECTIVE extremes of the 32-cell control/placebo grid (Jobs 58/61/62); the two
# extra (16,8) dropout cells (p=0.02, p=0.05) give a dropout comparison at the
# best-fitting architecture:
#   (16,8)        p=0   e50   lowest control OOS RMSE        (2.081 full-sample)
#   (32,16)       p=0   e100  HIGHEST placebo penalty        (~3.43 pp)
#   (128,64,32,16) p=0.1 e50  LOWEST placebo penalty         (~0.26-0.32 pp)
#   (32,16)       p=0.1 e50   lowest OOS/IS ratio among cells that still FIT the
#                             surface (ratio 1.31, OOS 2.23 ex-COVID; within ~0.3 pp of best)
# Intent: see how real compressed features behave at both ends of the
# fragility spectrum, rather than assuming what the placebo penalty predicts.
# Each config carries its OWN epoch count. Edit CONFIGS to change; array size
# must be len(CONFIGS) * 2 (0-11 for 6 configs).
#
# No GPU (limited shared pool; sequential batch_size=32 gains little).
# Resume-safe: resubmitting the same array index resumes from its checkpoint.
# Runtime: ~1-1.5 hr per 50-epoch subjob, ~2-3 hr for the 100-epoch ones.

FRAMEWORKS=(cnn cnnrv)
# "hidden_sizes:dropout:epochs"
CONFIGS=("16,8:0:50" "16,8:0.02:50" "16,8:0.05:50" "32,16:0:100" "128,64,32,16:0.1:50" "32,16:0.1:50")

N_CFG=${#CONFIGS[@]}
N_TOTAL=$(( ${#FRAMEWORKS[@]} * N_CFG ))
if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_TOTAL" ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID out of range (0-$((N_TOTAL - 1)))." >&2
    exit 1
fi

FW_IDX=$(( SLURM_ARRAY_TASK_ID / N_CFG ))
CFG_IDX=$(( SLURM_ARRAY_TASK_ID % N_CFG ))
FRAMEWORK=${FRAMEWORKS[$FW_IDX]}
CFG=${CONFIGS[$CFG_IDX]}
IFS=: read -r HIDDEN DROPOUT EPOCHS <<< "$CFG"

PROJ=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default
PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=$PROJ/63
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

for f in "$OUT_DIR/jiang_common.py" "$OUT_DIR/run_job63_compressed_features_tuned.py" \
         "$PROJ/54/amer_with_cnn_features.csv" "$PROJ/55/amer_with_cnn_rv_features.csv"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: expected file not found: $f" >&2
        exit 1
    fi
done

echo "Array task $SLURM_ARRAY_TASK_ID -> framework=$FRAMEWORK hidden=$HIDDEN dropout=$DROPOUT epochs=$EPOCHS"
echo "Node: $(hostname)   Start: $(date)"
"$PYTHON" -c "import torch, pandas; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

"$PYTHON" -u run_job63_compressed_features_tuned.py \
    --framework "$FRAMEWORK" \
    --outdir "$OUT_DIR" \
    --hidden "$HIDDEN" \
    --dropout "$DROPOUT" \
    --epochs "$EPOCHS"

echo "End: $(date)"
echo "Job 63 (task $SLURM_ARRAY_TASK_ID, $FRAMEWORK, $HIDDEN, p=$DROPOUT) done."
