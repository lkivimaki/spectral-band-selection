#!/bin/bash
#SBATCH --job-name=tune_k3_s2_srf
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --array=0-5
#SBATCH --output=logs/stage4/tune_k3_s2_srf_%A_%a.out
#SBATCH --error=logs/stage4/tune_k3_s2_srf_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/tune_k3

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Equal-budget k=3 Optuna tuning (Trial 0 + 35 TPE = 36 trials, 300k train, 100% val, seed=42)
# for official ESA Sentinel-2A SRF-convolved baselines (RGB, CIR, RE) on both LGBM and RF.
# Conservative overnight sizing: 24 CPUs, 64G RAM (>5x peak), 03:00:00 (>6x expected runtime).
PRESETS=(s2_srf_rgb s2_srf_cir s2_srf_re s2_srf_rgb s2_srf_cir s2_srf_re)
MODELS=(lgbm lgbm lgbm rf rf rf)

IDX=${SLURM_ARRAY_TASK_ID}
PRESET=${PRESETS[$IDX]}
MODEL=${MODELS[$IDX]}

python src/roihu_s2_srf_tune.py \
  --s2-preset "${PRESET}" \
  --model "${MODEL}" \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/tune_k3/${MODEL}_k3_${PRESET}_tuned.json"
