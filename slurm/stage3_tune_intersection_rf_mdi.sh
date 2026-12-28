#!/bin/bash
#SBATCH --job-name=tune_int_rfmdi
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --array=0-3
#SBATCH --output=logs/stage3/tune_int_rfmdi_%A_%a.out
#SBATCH --error=logs/stage3/tune_int_rfmdi_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage3 results/roihu/tune_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# 4 RF Own-Importance (MDI) Exp 2.3 tuning cells (chain after rf_k202_mdi job).
KS=(3 5 10 20)
K=${KS[$SLURM_ARRAY_TASK_ID]}

python src/roihu_tune_intersection.py \
  --bands-from-json "results/roihu/exp1/rf_k202_seed42.json" \
  --k "${K}" \
  --arm "importance" \
  --model rf \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/tune_intersection/rf_importance_k${K}_tuned.json"
