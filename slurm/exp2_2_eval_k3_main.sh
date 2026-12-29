#!/bin/bash
#SBATCH --job-name=exp2_2_eval_k3
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-49
#SBATCH --output=logs/exp2/eval_k3_main_%A_%a.out
#SBATCH --error=logs/exp2/eval_k3_main_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/exp2 results/roihu/exp2_eval

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Exp 2.2: Full 3.63M x 5-seed cross-matrix evaluation of LGBM beam winners and narrow S2 proxies.
SET_NAMES=(
  "vnir_only" "vnir_only"
  "vnir_swir" "vnir_swir"
  "s2_rgb" "s2_rgb"
  "s2_cir" "s2_cir"
  "s2_re" "s2_re"
)
MODELS=(lgbm rf lgbm rf lgbm rf lgbm rf lgbm rf)
BANDS=(
  "54,57,74" "54,57,74"
  "55,58,73" "55,58,73"
  "15,29,47" "15,29,47"
  "29,47,71" "29,47,71"
  "53,58,74" "53,58,74"
)
PARAMS=(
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
SEEDS=(42 101 202 303 404)

CFG_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
SEED_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))

SET_NAME=${SET_NAMES[$CFG_IDX]}
MODEL=${MODELS[$CFG_IDX]}
BAND=${BANDS[$CFG_IDX]}
PARAM=${PARAMS[$CFG_IDX]}
SEED=${SEEDS[$SEED_IDX]}

python src/roihu_exp2_eval_task.py \
  --band-set-name "${SET_NAME}" \
  --band-indices "${BAND}" \
  --model "${MODEL}" \
  --seed "${SEED}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --save-cm \
  --params-json "${PARAM}" \
  --output-json "results/roihu/exp2_eval/${MODEL}_${SET_NAME}_seed${SEED}.json"
