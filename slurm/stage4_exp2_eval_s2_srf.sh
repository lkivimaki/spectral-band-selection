#!/bin/bash
#SBATCH --job-name=exp2_eval_s2_srf
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-29
#SBATCH --output=logs/stage4/exp2_eval_s2_srf_%A_%a.out
#SBATCH --error=logs/stage4/exp2_eval_s2_srf_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/exp2_eval

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Full 3.63M x 5-seed evaluation of official ESA Sentinel-2A SRF-convolved baselines (RGB, CIR, RE).
# Conservative zero-OOM overnight sizing:
#   Tasks 0-14  (LGBM): default --cpus-per-task=16 --mem=64G --time=01:00:00 (~2.5-7m each).
#   Tasks 15-29 (RF):   override --cpus-per-task=64 --mem=256G --time=01:00:00
#                       (safe even if Optuna selects max_depth=None, min_samples_leaf=1, 350 trees).
PRESETS=(s2_srf_rgb s2_srf_cir s2_srf_re s2_srf_rgb s2_srf_cir s2_srf_re)
MODELS=(lgbm lgbm lgbm rf rf rf)
SEEDS=(42 101 202 303 404)

CFG_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
SEED_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))

PRESET=${PRESETS[$CFG_IDX]}
MODEL=${MODELS[$CFG_IDX]}
SEED=${SEEDS[$SEED_IDX]}

python src/roihu_s2_srf_eval.py \
  --band-set-name "${PRESET}" \
  --s2-preset "${PRESET}" \
  --model "${MODEL}" \
  --seed "${SEED}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --save-cm \
  --params-json "results/roihu/tune_k3/${MODEL}_k3_${PRESET}_tuned.json" \
  --output-json "results/roihu/exp2_eval/${MODEL}_${PRESET}_seed${SEED}.json"
