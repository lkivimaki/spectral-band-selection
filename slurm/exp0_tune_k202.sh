#!/bin/bash
#SBATCH --job-name=tune_k202
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --array=0-1
#SBATCH --output=logs/roihu/tune_k202_%A_%a.out
#SBATCH --error=logs/roihu/tune_k202_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/roihu results/roihu/tune_k202

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

MODELS=(lgbm rf)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
ALL_BANDS=$(seq -s, 0 201)

python src/roihu_tune_intersection.py \
  --band-indices "${ALL_BANDS}" \
  --arm "all_202" \
  --model "${MODEL}" \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/tune_k202/${MODEL}_k202_tuned.json"
