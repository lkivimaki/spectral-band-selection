#!/bin/bash
#SBATCH --job-name=probe_lgb_scale
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/scaling/%x_%j.out
#SBATCH --error=logs/scaling/%x_%j.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/scaling results/scaling

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

C=${SLURM_CPUS_PER_TASK}
C_PAD=$(printf "%02d" "${C}")

python src/roihu_probe_tune_scaling.py \
  --n-jobs "${C}" \
  --k 5 \
  --train-size 300000 \
  --output-json "results/scaling/probe_tune_lgbm_k5_c${C_PAD}.json"
