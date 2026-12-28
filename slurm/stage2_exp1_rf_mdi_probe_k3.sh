#!/bin/bash
#SBATCH --job-name=exp1_rf_k3_probe
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=logs/stage2/exp1_rf_k3_probe_%j.out
#SBATCH --error=logs/stage2/exp1_rf_k3_probe_%j.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage2 results/roihu/exp1

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

python src/roihu_exp1_task.py \
  --seed 42 \
  --k 3 \
  --model rf \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --ranking-json "results/roihu/exp1/rf_k202_seed42.json" \
  --output-json "results/roihu/exp1/rf_k3_seed42.json"
