#!/bin/bash
#SBATCH --job-name=tune_imp
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --array=0-7
#SBATCH --output=logs/roihu/tune_imp_%A_%a.out
#SBATCH --error=logs/roihu/tune_imp_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/roihu results/roihu/tune_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# 8 tasks = 2 models x 4 k-values (Own Importance Exp 2.3 re-tuning)
MODELS=(lgbm rf)
KS=(3 5 10 20)

M_IDX=$(( SLURM_ARRAY_TASK_ID / 4 ))
K_IDX=$(( SLURM_ARRAY_TASK_ID % 4 ))
MODEL=${MODELS[$M_IDX]}
K=${KS[$K_IDX]}

python src/roihu_tune_intersection.py \
  --bands-from-json "results/roihu/exp1/${MODEL}_k202_seed42.json" \
  --k "${K}" \
  --arm "importance" \
  --model "${MODEL}" \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/tune_intersection/${MODEL}_importance_k${K}_tuned.json"
