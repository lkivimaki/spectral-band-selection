#!/bin/bash
#SBATCH --job-name=exp1_rf_202_mdi
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --array=0-4
#SBATCH --output=logs/stage2/exp1_rf_202_mdi_%A_%a.out
#SBATCH --error=logs/stage2/exp1_rf_202_mdi_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage2 results/roihu/exp1

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

SEEDS=(42 101 202 303 404)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

python src/roihu_exp1_task.py \
  --seed "${SEED}" \
  --k 202 \
  --model rf \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/exp1/rf_k202_seed${SEED}.json"
