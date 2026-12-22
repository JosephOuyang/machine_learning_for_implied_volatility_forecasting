#!/bin/bash
# ============================================================================
# Job 56 submit script: array of 2 (CNN arm, CNN+RV arm), CPU only.
# ============================================================================
#SBATCH --job-name=job56_hestonfeature_cnn_compare
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --array=0-1
#SBATCH --output=job56_%A_%a.out
#SBATCH --error=job56_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 56: HestonFeature Seq, 5-day-ahead, complex (128,64,32,16), dropout=0.02.
# Mirrors Job 20's run_job_5day_ae.py exactly (same jiang_common.py, same
# label_col="label_pure_nn" + sigma_model_col=None direct-prediction
# convention -- confirmed directly from Job 20's real driver script, NOT
# the additive residual-correction mechanic used by "model-boosted"
# frameworks, which is a different family).
#
# Array task 0 -> HestonPlusCNN_sequential_five_day_ahead
#                 (Job 50's plain CNN bottleneck features, project 54)
# Array task 1 -> HestonPlusCNNRV_sequential_five_day_ahead
#                 (Job 51's CNN+RV bottleneck features, project 55)
#
# No GPU requested (sequential training doesn't need one, per instruction).

FRAMEWORKS=(HestonPlusCNN_sequential_five_day_ahead HestonPlusCNNRV_sequential_five_day_ahead)
FRAMEWORK=${FRAMEWORKS[$SLURM_ARRAY_TASK_ID]}

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/56
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

for f in "$OUT_DIR/jiang_common.py" \
        "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/54/amer_with_cnn_features.csv" \
        "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/55/amer_with_cnn_rv_features.csv"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: expected file not found: $f" >&2
        exit 1
    fi
done

echo "Array task $SLURM_ARRAY_TASK_ID -> $FRAMEWORK"
echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
"$PYTHON" -c "import torch, pandas; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

"$PYTHON" -u run_job56_hestonfeature_cnn_compare.py \
    --framework "$FRAMEWORK" \
    --outdir "$OUT_DIR" \
    --hidden 128,64,32,16 \
    --dropout 0.02

echo "End: $(date)"
echo "Job 56 (task $SLURM_ARRAY_TASK_ID, $FRAMEWORK) done."
