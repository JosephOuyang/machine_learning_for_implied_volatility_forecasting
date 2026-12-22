#!/bin/bash
# ============================================================================
# Job 30 submit script: runs generate_week30_training_set.py once (CPU, many workers).
# ============================================================================
#SBATCH --job-name=job30_tsgen_retry
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --output=job30_%j.out
#SBATCH --error=job30_%j.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
set -euo pipefail

# Job 30: generate the retry-safe, 4-window training sets.
#   - Same LHS process, bounds, fixed r/q as Week 21: 3,000,000 parameter
#     sets, 1 path each, full-truncation Euler, S0=100.
#   - FOUR windows (1008/756/504/252 days = 4/3/2/1 years), all sliced
#     from ONE 1008-day master simulation.
#   - Fixes the "rounds to zero" bug from Week 21 data: any row whose
#     price would round to 0.0000 at 4 decimals is re-simulated (fresh
#     noise, same parameters) until representable -- see the script
#     docstring for the full justification and mechanism.
# Outputs (next to the .py file):
#   week30_training_set_w1008.csv   (~27 GB)
#   week30_training_set_w0756.csv   (~20 GB)
#   week30_training_set_w0504.csv   (~14 GB)
#   week30_training_set_w0252.csv   (~7 GB)
#   week30_parameter_sets.csv       (shared labels)
# CPU-only: pure numpy/pandas, no GPU needed. Resume-safe: if the job
# dies, sbatch again -- finished chunk parts are skipped, unfinished
# chunks (including any retries) are re-simulated bit-identically.

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python

OUTDIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30
cd "$OUTDIR"

echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
echo "Outdir: $OUTDIR"
df -h "$OUTDIR" || true
"$PYTHON" -c "import numpy, pandas, scipy; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__)"

srun "$PYTHON" -u generate_week30_training_set.py

echo "End: $(date)"
