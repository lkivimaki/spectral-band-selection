#!/bin/bash
#SBATCH --job-name=exp2_3_eval_beam
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --array=0-59
#SBATCH --output=logs/exp2/eval_beam_%A_%a.out
#SBATCH --error=logs/exp2/eval_beam_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/exp2 results/roihu/exp2_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Full 3.63M x 5-seed evaluation for the 12 Exp 2.3 beam cells (60 tasks;
# Own-Importance arms k in {3, 5, 10, 20} are owned by exp2_3_eval_importance.sh):
#   Tasks 0-29  (LGBM): default --cpus-per-task=16 --mem=64G
#   Tasks 30-59 (RF):   override --cpus-per-task=64 --mem=256G
MODELS=(
  lgbm lgbm lgbm
  lgbm lgbm lgbm
  rf   rf   rf
  rf   rf   rf
)
ARMS=(
  beam_vnir_only beam_vnir_only beam_vnir_only
  beam_vnir_swir beam_vnir_swir beam_vnir_swir
  beam_vnir_only beam_vnir_only beam_vnir_only
  beam_vnir_swir beam_vnir_swir beam_vnir_swir
)
KS=(
  5 10 20
  5 10 20
  5 10 20
  5 10 20
)
SRCS=(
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
