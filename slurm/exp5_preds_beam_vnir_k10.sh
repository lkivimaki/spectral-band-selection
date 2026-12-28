#!/bin/bash
#SBATCH --job-name=preds_vk10
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --array=0-1
#SBATCH --output=logs/roihu/preds_vk10_%A_%a.out
#SBATCH --error=logs/roihu/preds_vk10_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/roihu results/roihu/exp5

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

TAGS=(beam_vnir_k10_lgbm beam_vnir_k10_rf)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}

python src/roihu_export_preds_suite.py \
  --tag "${TAG}" \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}"
