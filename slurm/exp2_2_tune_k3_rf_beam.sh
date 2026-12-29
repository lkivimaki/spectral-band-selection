#!/bin/bash
#SBATCH --job-name=tune_k3_rfbeam
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-3
#SBATCH --output=logs/stage2/tune_k3_rfbeam_%A_%a.out
#SBATCH --error=logs/stage2/tune_k3_rfbeam_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage2 results/roihu/tune_k3

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Frozen k=3 equal-budget Optuna tuning (Trial 0 + 35 TPE = 36 trials, 300k train, 100% val, seed=42)
# for RF's own k=3 beam winners (from beam_rf_*_k20_seed42.json) on both LGBM and RF.
MODELS=(lgbm rf lgbm rf)
BANDS=("57,76,99" "57,76,99" "55,58,72" "55,58,72")
OUTS=(
  "results/roihu/tune_k3/lgbm_k3_rf_beam_vnir_tuned.json"
  "results/roihu/tune_k3/rf_k3_rf_beam_vnir_tuned.json"
  "results/roihu/tune_k3/lgbm_k3_rf_beam_vnir_swir_tuned.json"
  "results/roihu/tune_k3/rf_k3_rf_beam_vnir_swir_tuned.json"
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
