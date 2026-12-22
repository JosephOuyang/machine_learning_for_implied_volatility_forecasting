#!/bin/bash
# ============================================================================
# Job 44 submit script: one array task per window length (252 and 504 days), one GPU each.
# ============================================================================
#SBATCH --job-name=job44_cnn_init1
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --gres=gpu:nvidia-l40:1
#SBATCH --array=0-1
#SBATCH --output=job44_%A_%a.out
#SBATCH --error=job44_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
set -euo pipefail

# Job 44: 1D CNN architecture (Schafer's original suggestion) + (price +
# squared-log-returns/dt) features (Job 37/38's winning feature set),
# init-1 scale, on the Job 30 shorter-window datasets.
# Array task 0 -> window 252   Array task 1 -> window 504
# 6 dilated Conv1d layers (dilation 1..32) -> global avg pool -> 6-dim
# linear latent -> dense head (6->256->5). Global pooling means the
# SAME architecture/hyperparameters run unchanged on both window
# lengths -- a cleaner 252-vs-504 comparison than the dense jobs had.
# Motivated by Jobs 41/42 showing added MLP depth did not help: a dense
# layer has no notion of temporal locality (must relearn a pattern
# separately at every position); a conv kernel is reused (convolved) at
# every position, matching kappa/xi/rho's lag-dependent structure.
# Controlled identical to every prior job: seed 42, 200 epochs, batch
# 2048, lr 1e-3, 70/30 R-split, dropout 0.1.
# mem=64GB. Outputs paramnet_w{W}_* to project 43. Resume-safe: guard
# checks scale + feature_set + arch (arch="cnn1d" distinguishes from
# every dense job in this family).

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python

DATA=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30
OUTDIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/44
mkdir -p "$OUTDIR"
cd "$OUTDIR"

WINDOWS=(252 504)
W=${WINDOWS[$SLURM_ARRAY_TASK_ID]}
TAG=$(printf "w%04d" "$W")

if [ ! -f "$DATA/week30_training_set_${TAG}.csv" ] \
   && [ ! -f "$OUTDIR/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/31/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/37/features_${TAG}.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/43/features_${TAG}.npy" ]; then
    echo "no training data for $TAG (CSV in Job 30, or npy cache in the Job 30-derived family)" >&2
    exit 1
fi

echo "Array task $SLURM_ARRAY_TASK_ID -> window $W (CNN, init-1)"
echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PYTHON" -c "import torch, numpy, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

srun "$PYTHON" -u train_job44_cnn_init1.py --window "$W" --epochs 200 --dropout 0.1

echo "End: $(date)"
