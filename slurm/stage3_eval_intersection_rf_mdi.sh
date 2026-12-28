#!/bin/bash
#SBATCH --job-name=eval_int_rfmdi
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --array=0-19
#SBATCH --output=logs/stage3/eval_int_rfmdi_%A_%a.out
#SBATCH --error=logs/stage3/eval_int_rfmdi_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage3 results/roihu/exp2_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Full 3.63M x 5 seeds for the 4 RF Own-Importance (MDI) Exp 2.3 cells (20 tasks).
KS=(3 5 10 20)
SEEDS=(42 101 202 303 404)

K_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
S_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
K=${KS[$K_IDX]}
SEED=${SEEDS[$S_IDX]}

python src/roihu_exp2_eval_task.py \
  --band-set-name "rf_importance_k${K}" \
  --bands-from-json "results/roihu/exp1/rf_k202_seed42.json" \
  --k "${K}" \
  --model rf \
  --seed "${SEED}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --params-json "results/roihu/tune_intersection/rf_importance_k${K}_tuned.json" \
  --output-json "results/roihu/exp2_intersection/rf_importance_k${K}_seed${SEED}.json"
