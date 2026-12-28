#!/bin/bash
#SBATCH --job-name=exp5_k202
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=112G
#SBATCH --array=0-1
#SBATCH --output=logs/roihu/exp5_k202_%A_%a.out
#SBATCH --error=logs/roihu/exp5_k202_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/roihu results/roihu/exp5

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

TAGS=(202_band_lgbm 202_band_rf)
MODELS=(lgbm rf)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

python src/roihu_exp5_preds.py \
  --tag "${TAG}" \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --params-json "results/roihu/tune_k202/${MODEL}_k202_tuned.json"
