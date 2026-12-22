#!/bin/bash
# ============================================================================
# Job 55 submit script: one CPU run, Job 51's checkpoint.
# ============================================================================
#SBATCH --job-name=job55_cnn_deploy_rv_features
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --output=job55_%j.out
#SBATCH --error=job55_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 55: same deployment pipeline as Job 54, but using Job 51's trained
# CNN (5 channels: price, daily variance, RV5, RV60, derivative-of-gap;
# kernel_size=15; TRIMMED 948-day exposed window) instead of Job 50's
# plain 2-channel model. Produces a SEPARATE output file from Job 54's,
# so both feature sets can be evaluated independently or compared.
#
# NO GPU (same reasoning as Job 54): batches every valid day's window
# into ONE forward pass total -- trivial compute for an ~83K-param model.
#
# Reads:  /home/export/calebouy/ondemand/data/amer_with_labels.csv        (CONFIRMED)
#         /home/export/calebouy/ondemand/data/sp100_underlying_17y_before_20160104_to_20230831.csv  (CONFIRMED)
#         /51/paramnet_w1008_final.pt   (CONFIRMED via file browser -- Job 51
#                                        was a single run, NOT a sweep like
#                                        Job 50, so its filename has no
#                                        "_k15_" suffix)
# Writes: everything into this directory (/55).

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python

JIANG_CSV=/home/export/calebouy/ondemand/data/amer_with_labels.csv
UNDERLYING_CSV=/home/export/calebouy/ondemand/data/sp100_underlying_17y_before_20160104_to_20230831.csv
CNN_MODEL_PT=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/51/paramnet_w1008_final.pt
OUT_DIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/55
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

for f in "$JIANG_CSV" "$UNDERLYING_CSV" "$CNN_MODEL_PT"; do
    if [ ! -f "$f" ]; then
        echo "$f not found -- check the path (see comments above) or that upstream jobs finished correctly." >&2
        exit 1
    fi
done

echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
"$PYTHON" -c "import torch, numpy, pandas; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

srun "$PYTHON" train_job55_cnn_deploy_rv_features.py \
    --jiang_csv "$JIANG_CSV" \
    --underlying_csv "$UNDERLYING_CSV" \
    --cnn_model_pt "$CNN_MODEL_PT" \
    --out_dir "$OUT_DIR"

echo "End: $(date)"
echo "Job 55 (CNN-RV feature deployment) done."
