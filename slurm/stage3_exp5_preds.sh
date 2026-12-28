#!/bin/bash
#SBATCH --job-name=exp5_preds
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=logs/stage3/%x_%j.out
#SBATCH --error=logs/stage3/%x_%j.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage3 results/roihu/exp5

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

TAG=${1:?Usage: sbatch slurm/stage3_exp5_preds.sh <202_band_lgbm|3_band_lgbm|202_band_rf|3_band_rf>}

python src/roihu_exp5_preds.py \
  --tag "${TAG}" \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}"
