#!/bin/bash
# ============================================================================
# Job 38 submit script: one array task per window length (252 and 504 days), one GPU each.
# ============================================================================
#SBATCH --job-name=job38_sqret_dt_init1
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --gres=gpu:nvidia-l40:1
#SBATCH --array=0-1
#SBATCH --output=job38_%A_%a.out
#SBATCH --error=job38_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
set -euo pipefail

# Job 38: price + (squared-log-returns / dt) features, init-1 scale,
# ORIGINAL simple architecture (not the Job 31/32/35/36 deep variant),
# on the Job 30 shorter-window datasets.
# Array task 0 -> window 252   Array task 1 -> window 504
# Feature: [S_1..S_W, r_1^2/dt..r_{W-1}^2/dt] (input_dim=2W-1), dt=1/252
# matching Job 21/30's simulation constant. r_t^2/dt ~ v_t (realized-
# variance estimator), fixing the scale mismatch between the tiny raw
# squared-returns block (~1e-4) and the price block (Jobs 33/34's issue)
# by lifting it to ~O(0.05-0.5), comparable to v0/theta. Squared returns
# are scale-invariant so only the price half differs from Job 37 (the
# init-100 twin, raw price).
# Architecture: input -> 256 -> 6 -> 256 -> 5, Dropout(0.1) after each
# hidden layer. Controlled identical to Jobs 31-36 otherwise: seed 42,
# 200 epochs, batch 2048, lr 1e-3, 70/30 R-split.
# mem=64GB (same sizing lesson as Job 33/34's OOM). Outputs
# paramnet_w{W}_* to project 37. Resume-safe: guard checks scale AND a
# NEW feature_set stamp (input_dim alone would NOT catch a Job 33/34
# checkpoint, since dimension is unchanged -- only the feature VALUES
# differ).

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python

DATA=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30
OUTDIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/38
mkdir -p "$OUTDIR"
cd "$OUTDIR"

WINDOWS=(252 504)
W=${WINDOWS[$SLURM_ARRAY_TASK_ID]}
TAG=$(printf "w%04d" "$W")

if [ ! -f "$DATA/week30_training_set_${TAG}.csv" ] \
   && [ ! -f "$OUTDIR/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/31/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/32/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/33/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/34/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/35/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/36/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/37/features_${TAG}.npy" ]; then
    echo "no training data for $TAG (CSV in Job 30, or npy cache in 31-38)" >&2
    exit 1
fi

echo "Array task $SLURM_ARRAY_TASK_ID -> window $W (sqreturns/dt, init-1)"
echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PYTHON" -c "import torch, numpy, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

srun "$PYTHON" -u train_job38_sqret_over_dt_init1.py --window "$W" --epochs 200 --dropout 0.1

echo "End: $(date)"
