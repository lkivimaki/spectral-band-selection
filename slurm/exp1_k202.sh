#!/bin/bash
#SBATCH --job-name=exp1_k202
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --array=0-9
#SBATCH --output=logs/roihu/exp1_k202_%A_%a.out
#SBATCH --error=logs/roihu/exp1_k202_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/roihu results/roihu/exp1

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

MODELS=(lgbm rf)
SEEDS=(42 101 202 303 404)

M_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
S_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
MODEL=${MODELS[$M_IDX]}
SEED=${SEEDS[$S_IDX]}

python src/roihu_exp1_task.py \
  --seed "${SEED}" \
  --k 202 \
  --model "${MODEL}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --params-json "results/roihu/tune_k202/${MODEL}_k202_tuned.json" \
  --output-json "results/roihu/exp1/${MODEL}_k202_seed${SEED}.json"
