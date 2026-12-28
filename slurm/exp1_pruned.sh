#!/bin/bash
#SBATCH --job-name=exp1_pruned
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --array=0-69
#SBATCH --output=logs/roihu/exp1_pruned_%A_%a.out
#SBATCH --error=logs/roihu/exp1_pruned_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/roihu results/roihu/exp1

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

MODELS=(lgbm rf)
KS=(100 50 20 10 5 4 3)
SEEDS=(42 101 202 303 404)

# 70 tasks = 2 models x 7 k-values x 5 seeds
M_IDX=$(( SLURM_ARRAY_TASK_ID / 35 ))
REM=$(( SLURM_ARRAY_TASK_ID % 35 ))
K_IDX=$(( REM / 5 ))
S_IDX=$(( REM % 5 ))

MODEL=${MODELS[$M_IDX]}
K=${KS[$K_IDX]}
SEED=${SEEDS[$S_IDX]}

python src/roihu_exp1_task.py \
  --seed "${SEED}" \
  --k "${K}" \
  --model "${MODEL}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --ranking-json "results/roihu/exp1/${MODEL}_k202_seed${SEED}.json" \
  --params-json "results/roihu/tune_k202/${MODEL}_k202_tuned.json" \
  --output-json "results/roihu/exp1/${MODEL}_k${K}_seed${SEED}.json"
