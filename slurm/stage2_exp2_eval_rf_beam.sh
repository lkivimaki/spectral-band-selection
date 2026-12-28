#!/bin/bash
#SBATCH --job-name=exp2_eval_rfbeam
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-19
#SBATCH --output=logs/stage2/exp2_eval_rfbeam_%A_%a.out
#SBATCH --error=logs/stage2/exp2_eval_rfbeam_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage2 results/roihu/exp2_eval

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Full 3.63M x 5-seed cross-matrix evaluation of RF's own k=3 beam winners on both LGBM and RF.
SET_NAMES=("rf_beam_vnir_only" "rf_beam_vnir_only" "rf_beam_vnir_swir" "rf_beam_vnir_swir")
MODELS=(lgbm rf lgbm rf)
BANDS=("57,76,99" "57,76,99" "55,58,72" "55,58,72")
PARAMS=(
  "results/roihu/tune_k3/lgbm_k3_rf_beam_vnir_tuned.json"
  "results/roihu/tune_k3/rf_k3_rf_beam_vnir_tuned.json"
  "results/roihu/tune_k3/lgbm_k3_rf_beam_vnir_swir_tuned.json"
  "results/roihu/tune_k3/rf_k3_rf_beam_vnir_swir_tuned.json"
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
