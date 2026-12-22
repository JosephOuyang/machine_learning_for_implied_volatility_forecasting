#!/bin/bash
# ============================================================================
# Job 54 submit script: one CPU run (all days encoded in a single forward pass).
# ============================================================================
#SBATCH --job-name=job54_cnn_deploy_features
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --output=job54_%j.out
#SBATCH --error=job54_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
set -euo pipefail

# Job 54: deploy Job 50's trained CNN (kernel_size=15 arm) on the real
# S&P 100 underlying series and amer_with_labels.csv, producing a
# 6-dim CNN-bottleneck feature per TRADING DAY (not per day/type like
# Job 19's autoencoders, since there's one underlying series, not
# separate call/put price grids).
#
# NO GPU (unlike Job 19): Job 19 loops per day, running a separate tiny
# forward pass ~4000 times (2000 days x call/put). Job 54 instead
# batches EVERY valid day's window into ONE tensor and does a SINGLE
# forward pass total -- a GPU would add queue wait for no real benefit
# on a workload this small (~81K-param model, ~2000 rows).
#
# Reads:  /home/export/calebouy/ondemand/data/amer_with_labels.csv        (CONFIRMED path, from Job 19's own submit.sh)
#         /home/export/calebouy/ondemand/data/sp100_underlying_17y_before_20160104_to_20230831.csv  (CONFIRMED via file browser -- 113.58 kB, sits directly alongside amer_with_labels.csv)
#         /50/paramnet_w1008_k15_final.pt   (CONFIRMED to exist at this exact path, from the Job 50 directory listing)
# Writes: everything into this directory (/54).

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python

JIANG_CSV=/home/export/calebouy/ondemand/data/amer_with_labels.csv
UNDERLYING_CSV=/home/export/calebouy/ondemand/data/sp100_underlying_17y_before_20160104_to_20230831.csv
CNN_MODEL_PT=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/50/paramnet_w1008_k15_final.pt
OUT_DIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/54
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

srun "$PYTHON" train_job54_cnn_deploy_features.py \
    --jiang_csv "$JIANG_CSV" \
    --underlying_csv "$UNDERLYING_CSV" \
    --cnn_model_pt "$CNN_MODEL_PT" \
    --out_dir "$OUT_DIR"

echo "End: $(date)"
echo "Job 54 (CNN feature deployment) done."
