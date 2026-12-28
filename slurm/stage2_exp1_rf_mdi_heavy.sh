#!/bin/bash
#SBATCH --job-name=exp1_rf_mdi_h
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=112G
#SBATCH --array=0-9
#SBATCH --output=logs/stage2/exp1_rf_mdi_h_%A_%a.out
#SBATCH --error=logs/stage2/exp1_rf_mdi_h_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage2 results/roihu/exp1

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

KS=(100 50)
SEEDS=(42 101 202 303 404)

K_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
S_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
K=${KS[$K_IDX]}
SEED=${SEEDS[$S_IDX]}

python src/roihu_exp1_task.py \
  --seed "${SEED}" \
  --k "${K}" \
  --model rf \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --ranking-json "results/roihu/exp1/rf_k202_seed${SEED}.json" \
  --output-json "results/roihu/exp1/rf_k${K}_seed${SEED}.json"
