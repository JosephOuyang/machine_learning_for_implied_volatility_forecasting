#!/bin/bash
# ============================================================================
# Job 50 submit script: one array task per kernel size (9 and 15), one GPU each.
# ============================================================================
#SBATCH --job-name=job50_cnn_kernel_sweep_w1008
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --gres=gpu:nvidia-l40:1
#SBATCH --array=0-1
#SBATCH --output=job50_%A_%a.out
#SBATCH --error=job50_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
set -euo pipefail

# Job 50: Job 47's w1008 setup (Job 43/44's architecture, full 1008-day
# window, init-1), kernel_size swept over {9, 15} instead of fixed at 3.
# Array task 0 -> kernel_size 9   Array task 1 -> kernel_size 15
#
# WHY THIS REGIME DIFFERS FROM JOB 49: at w0252/w0504, k=9's receptive
# field (505 days) already EXCEEDS the entire window -- so widening
# further mostly re-covers already-visible ground (Job 49's test).
# At w1008 (1007 days), NEITHER k=9 (RF=505) NOR k=15 (RF=883) reaches
# the full window -- kernel widening here genuinely extends how much
# NEW calendar time becomes visible. This is the regime where the two
# independently-validated positive levers (longer window: Job 47's
# +9.3pp kappa VE; wider kernel: Job 48's +1.0pp kappa VE) can plausibly
# compound. Strongest candidate so far for further moving kappa.
#
# mem=96GB: matches Job 47's sizing (w1008's feature tensor is ~2x
# w0504's). CACHE REUSE: reuses Job 47's already-cached w1008 raw-price
# npy (the ~27GB master CSV) -- avoids a second CSV reparse.
# Both array tasks write to the SAME project 50 directory but with
# kernel_size embedded in every output filename (paramnet_w1008_k9_* /
# paramnet_w1008_k15_*) to avoid collision -- NOTE this differs from
# every prior job's plain paramnet_w{W}_* naming, since two kernel
# sizes now share one window/directory.
# Resume-safe: 5-way guard (scale+feature_set+arch+pooling+kernel_size).

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python

DATA=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30
OUTDIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/50
mkdir -p "$OUTDIR"
cd "$OUTDIR"

KERNELS=(9 15)
K=${KERNELS[$SLURM_ARRAY_TASK_ID]}

if [ ! -f "$DATA/week30_training_set_w1008.csv" ] \
   && [ ! -f "$OUTDIR/features_w1008.npy" ] \
   && [ ! -f "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/47/features_w1008.npy" ]; then
    echo "week30_training_set_w1008.csv not found -- did Job 30 finish?" >&2
    exit 1
fi

echo "Array task $SLURM_ARRAY_TASK_ID -> kernel_size $K (w1008, init-1)"
echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
df -h "$OUTDIR" || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PYTHON" -c "import torch, numpy, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

srun "$PYTHON" -u train_job50_cnn_kernel_sweep_w1008_init1.py --kernel_size "$K" --epochs 200 --dropout 0.1

echo "End: $(date)"
