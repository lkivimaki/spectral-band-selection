#!/bin/bash
#SBATCH --job-name=eval_imp
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --array=0-39
#SBATCH --output=logs/roihu/eval_imp_%A_%a.out
#SBATCH --error=logs/roihu/eval_imp_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/roihu results/roihu/exp2_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# 40 tasks = 2 models x 4 k-values x 5 seeds (Own Importance Exp 2.3 full 3.63M eval)
MODELS=(lgbm rf)
KS=(3 5 10 20)
SEEDS=(42 101 202 303 404)

M_IDX=$(( SLURM_ARRAY_TASK_ID / 20 ))
REM=$(( SLURM_ARRAY_TASK_ID % 20 ))
K_IDX=$(( REM / 5 ))
S_IDX=$(( REM % 5 ))

MODEL=${MODELS[$M_IDX]}
K=${KS[$K_IDX]}
SEED=${SEEDS[$S_IDX]}

python src/roihu_exp2_eval_task.py \
  --band-set-name "${MODEL}_importance_k${K}" \
  --bands-from-json "results/roihu/exp1/${MODEL}_k202_seed42.json" \
  --k "${K}" \
  --model "${MODEL}" \
  --seed "${SEED}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --params-json "results/roihu/tune_intersection/${MODEL}_importance_k${K}_tuned.json" \
  --output-json "results/roihu/exp2_intersection/${MODEL}_importance_k${K}_seed${SEED}.json"
