#!/bin/bash
#SBATCH --job-name=exp2_2_tune_k3
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-9
#SBATCH --output=logs/exp2/tune_k3_main_%A_%a.out
#SBATCH --error=logs/exp2/tune_k3_main_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/exp2 results/roihu/tune_k3

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Exp 2.2: Equal-budget Optuna TPE tuning (Trial 0 + 35 TPE = 36 trials, 300k train, 100% val, seed=42)
# for LGBM beam winners (vnir_only, vnir_swir) and narrow EnMAP Sentinel-2 proxies (RGB, CIR, RE).
MODELS=(lgbm rf lgbm rf lgbm rf lgbm rf lgbm rf)
BANDS=(
  "54,57,74" "54,57,74"
  "55,58,73" "55,58,73"
  "15,29,47" "15,29,47"
  "29,47,71" "29,47,71"
  "53,58,74" "53,58,74"
)
OUTS=(
  "results/roihu/tune_k3/lgbm_k3_vnir_tuned.json"
  "results/roihu/tune_k3/rf_k3_vnir_tuned.json"
  "results/roihu/tune_k3/lgbm_k3_vnir_swir_tuned.json"
  "results/roihu/tune_k3/rf_k3_vnir_swir_tuned.json"
  "results/roihu/tune_k3/lgbm_k3_s2_rgb_tuned.json"
  "results/roihu/tune_k3/rf_k3_s2_rgb_tuned.json"
  "results/roihu/tune_k3/lgbm_k3_s2_cir_tuned.json"
  "results/roihu/tune_k3/rf_k3_s2_cir_tuned.json"
  "results/roihu/tune_k3/lgbm_k3_s2_re_tuned.json"
  "results/roihu/tune_k3/rf_k3_s2_re_tuned.json"
)

IDX=${SLURM_ARRAY_TASK_ID}

python src/roihu_tune_k3.py \
  --band-indices "${BANDS[$IDX]}" \
  --model "${MODELS[$IDX]}" \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "${OUTS[$IDX]}"
