#!/bin/bash
#SBATCH --job-name=exp2_3_tune_beam
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --array=0-11
#SBATCH --output=logs/exp2/tune_beam_%A_%a.out
#SBATCH --error=logs/exp2/tune_beam_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/exp2 results/roihu/tune_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# 12 Exp 2.3 beam tuning tasks (k in {5, 10, 20}; k=3 covered by Exp 2.2 tune_k3,
# and Own-Importance arms k in {3, 5, 10, 20} are owned by exp2_3_tune_importance.sh):
#   0-2:  lgbm beam_vnir_only  (k=5, 10, 20)
#   3-5:  lgbm beam_vnir_swir  (k=5, 10, 20)
#   6-8:  rf   beam_vnir_only  (k=5, 10, 20)
#   9-11: rf   beam_vnir_swir  (k=5, 10, 20)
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

I=${SLURM_ARRAY_TASK_ID}
MODEL=${MODELS[$I]}
ARM=${ARMS[$I]}
K=${KS[$I]}
SRC=${SRCS[$I]}

python src/roihu_tune_intersection.py \
  --bands-from-json "${SRC}" \
  --k "${K}" \
  --arm "${ARM}" \
  --model "${MODEL}" \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/tune_intersection/${MODEL}_${ARM}_k${K}_tuned.json"
