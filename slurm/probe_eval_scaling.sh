#!/bin/bash
#SBATCH --job-name=probe_eval
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=logs/scaling/%x_%j.out
#SBATCH --error=logs/scaling/%x_%j.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/scaling results/scaling

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

MODEL=${1:?Usage: sbatch slurm/probe_eval_scaling.sh <lgbm|rf>}
C=${SLURM_CPUS_PER_TASK}
C_PAD=$(printf "%03d" "${C}")

python src/roihu_probe_eval_scaling.py \
  --model "${MODEL}" \
  --n-jobs "${C}" \
  --output-json "results/scaling/probe_eval_${MODEL}_k20_c${C_PAD}.json"
