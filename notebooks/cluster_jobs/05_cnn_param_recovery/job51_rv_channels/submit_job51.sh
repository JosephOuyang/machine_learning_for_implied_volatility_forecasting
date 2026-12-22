#!/bin/bash
# ============================================================================
# Job 51 submit script: single run, 1,008-day window, kernel 15, one GPU.
# ============================================================================
#SBATCH --job-name=job51_cnn_rv_features_k15_w1008
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --gres=gpu:nvidia-l40:1
#SBATCH --output=job51_%j.out
#SBATCH --error=job51_%j.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200GB
set -euo pipefail

# Job 51: adds multi-scale realized-variance features (RV5, RV60, and
# the derivative of their gap) to the WINNING CNN config found so far --
# kernel_size=15, window=1008, avg-pool-only, init-1.
#
# FEATURES: 5 channels -- price, daily variance (r_t^2/dt), RV5 (5-day
# rolling mean), RV60 (60-day rolling mean), derivative of (RV5-RV60).
# The GAP itself (RV5-RV60) is deliberately NOT its own channel -- both
# Joseph and Schafer agreed in the Week 21 meeting this is redundant
# (any linear layer can form it from RV5 and RV60 alone). The
# DERIVATIVE, despite Schafer noting a CNN should in principle compute
# it itself, IS included per his own final instruction: "I would
# certainly implement that and see what it does."
# RV5/RV60 use an EXPANDING window for early days (no external burn-in
# data needed, matches pandas .rolling(k, min_periods=1)) -- keeps the
# window at EXACTLY 1008 days, no new data generation required.
#
# mem=200GB: the ORIGINAL 160GB request OOM'd -- numpy slicing (the
# window trim) creates a VIEW not a copy, so several "trimmed" arrays
# secretly still held their FULL untrimmed buffers alive, and np.stack
# needed all 5 source arrays plus the new output simultaneously. FIXED:
# build_sequence_features now writes directly into a pre-allocated
# output array, freeing each large intermediate immediately after use.
# 200GB requested with real margin on top of the corrected, much lower
# actual peak.
#
# HELD CONSTANT vs Job 50 (kernel=15 arm): base_channels=32,
# num_conv_layers=6, dilation 1..32, pooling=avg-only, dropout=0.1,
# kernel_size=15, seed=42, 200 epochs, batch 2048, lr 1e-3, 70/30
# split, init-1 scale, week30_training_set_w1008.csv. ONLY the input
# channels (2 -> 5) differ.
#
# Outputs paramnet_w1008_* to project 51. Resume-safe: 5-way guard
# (scale + feature_set + arch + pooling + kernel_size) -- feature_set
# is a NEW stamp ("price_sqret_rv5_rv60_derivgap_over_dt") distinct
# from every prior job, so no cross-job checkpoint collision is
# possible.

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python

DATA=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30
OUTDIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/51
mkdir -p "$OUTDIR"
cd "$OUTDIR"

if [ ! -f "$DATA/week30_training_set_w1008.csv" ] \
   && [ ! -f "$OUTDIR/features_w1008.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/47/features_w1008.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/50/features_w1008.npy" ]; then
    echo "week30_training_set_w1008.csv not found -- did Job 30 finish?" >&2
    exit 1
fi

echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
df -h "$OUTDIR" || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PYTHON" -c "import torch, numpy, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

srun "$PYTHON" -u train_job51_cnn_rv_features_k15_w1008_init1.py --epochs 200 --dropout 0.1 --kernel_size 15

echo "End: $(date)"
