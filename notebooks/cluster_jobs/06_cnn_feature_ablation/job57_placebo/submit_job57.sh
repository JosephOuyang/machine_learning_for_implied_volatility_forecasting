#!/bin/bash
# ============================================================================
# Job 57 submit script: single run, CPU only.
# ============================================================================
#SBATCH --job-name=job57_hestonfeature_placebo_control
#SBATCH --partition=statds_condo
#SBATCH --account=statds
#SBATCH --output=job57_%j.out
#SBATCH --error=job57_%j.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
set -euo pipefail

# Job 57: placebo control for Job 56's HestonPlusCNN / HestonPlusCNNRV.
# Same 6-feature-day-constant structure, but pure Gaussian noise instead
# of real CNN bottleneck values -- isolates whether the OOS damage seen
# in Job 56 is generic to ANY extra day-constant input dimensions in
# this training setup, or specific to what the CNN encodes.
#
# 800 EPOCHS, DELIBERATELY NOT REDUCED: this job's entire value depends
# on being directly comparable to the already-completed 800-epoch Job 56
# and HestonFeature control runs. Future jobs may move to fewer epochs
# for speed, but not this one -- changing epoch count here would
# reintroduce exactly the confound this comparison is designed to avoid.
#
# No GPU requested (sequential training doesn't need one, matching
# Job 56's convention).

# *** EDIT DATA BELOW if amer_with_labels.csv is not at this path ***
DATA=/home/export/calebouy/ondemand/data/amer_with_labels.csv

PYTHON=/home/export/calebouy/.conda/envs/ivol/bin/python
OUT_DIR=/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/57
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

for f in "$OUT_DIR/jiang_common.py" "$DATA"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: expected file not found: $f" >&2
        exit 1
    fi
done

echo "Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
"$PYTHON" -c "import torch, pandas; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

"$PYTHON" -u run_job57_hestonfeature_placebo_control.py \
    --data "$DATA" \
    --outdir "$OUT_DIR" \
    --hidden 128,64,32,16 \
    --dropout 0.02 \
    --seed 42

echo "End: $(date)"
echo "Job 57 (placebo control) done."
