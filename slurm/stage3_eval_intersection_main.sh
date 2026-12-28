#!/bin/bash
#SBATCH --job-name=eval_int_main
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --array=0-79
#SBATCH --output=logs/stage3/eval_int_main_%A_%a.out
#SBATCH --error=logs/stage3/eval_int_main_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage3 results/roihu/exp2_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Full 3.63M x 5 seeds for the 16 Batch-A Exp 2.3 cells (80 tasks).
MODELS=(
  lgbm lgbm lgbm lgbm
  lgbm lgbm lgbm
  lgbm lgbm lgbm
  rf   rf   rf
  rf   rf   rf
)
ARMS=(
  importance importance importance importance
  beam_vnir_only beam_vnir_only beam_vnir_only
  beam_vnir_swir beam_vnir_swir beam_vnir_swir
  beam_vnir_only beam_vnir_only beam_vnir_only
  beam_vnir_swir beam_vnir_swir beam_vnir_swir
)
KS=(
  3 5 10 20
  5 10 20
  5 10 20
  5 10 20
  5 10 20
)
SRCS=(
  "results/roihu/exp1/lgbm_k202_seed42.json"
  "results/roihu/exp1/lgbm_k202_seed42.json"
  "results/roihu/exp1/lgbm_k202_seed42.json"
  "results/roihu/exp1/lgbm_k202_seed42.json"
  "results/roihu/exp2/beam_vnir_only_k20_seed42.json"
  "results/roihu/exp2/beam_vnir_only_k20_seed42.json"
  "results/roihu/exp2/beam_vnir_only_k20_seed42.json"
  "results/roihu/exp2/beam_vnir_swir_k20_seed42.json"
  "results/roihu/exp2/beam_vnir_swir_k20_seed42.json"
  "results/roihu/exp2/beam_vnir_swir_k20_seed42.json"
  "results/roihu/exp2/beam_rf_vnir_only_k20_seed42.json"
  "results/roihu/exp2/beam_rf_vnir_only_k20_seed42.json"
  "results/roihu/exp2/beam_rf_vnir_only_k20_seed42.json"
  "results/roihu/exp2/beam_rf_vnir_swir_k20_seed42.json"
  "results/roihu/exp2/beam_rf_vnir_swir_k20_seed42.json"
  "results/roihu/exp2/beam_rf_vnir_swir_k20_seed42.json"
)
SEEDS=(42 101 202 303 404)

CFG_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
SEED_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))

MODEL=${MODELS[$CFG_IDX]}
ARM=${ARMS[$CFG_IDX]}
K=${KS[$CFG_IDX]}
SRC=${SRCS[$CFG_IDX]}
SEED=${SEEDS[$SEED_IDX]}

python src/roihu_exp2_eval_task.py \
  --band-set-name "${MODEL}_${ARM}_k${K}" \
  --bands-from-json "${SRC}" \
  --k "${K}" \
  --model "${MODEL}" \
  --seed "${SEED}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --params-json "results/roihu/tune_intersection/${MODEL}_${ARM}_k${K}_tuned.json" \
  --output-json "results/roihu/exp2_intersection/${MODEL}_${ARM}_k${K}_seed${SEED}.json"
