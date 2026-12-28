#!/bin/bash
#SBATCH --job-name=tune_int_main
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --array=0-15
#SBATCH --output=logs/stage3/tune_int_main_%A_%a.out
#SBATCH --error=logs/stage3/tune_int_main_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage3 results/roihu/tune_intersection

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# 16 Exp 2.3 cells ready immediately (zero dependency on RF k=202 MDI):
#   0-3:   lgbm importance       (k=3, 5, 10, 20)
#   4-6:   lgbm beam_vnir_only   (k=5, 10, 20)   [k=3 already in tune_k3/]
#   7-9:   lgbm beam_vnir_swir   (k=5, 10, 20)   [k=3 already in tune_k3/]
#   10-12: rf   beam_vnir_only   (k=5, 10, 20)   [k=3 covered by Exp 2.2]
#   13-15: rf   beam_vnir_swir   (k=5, 10, 20)   [k=3 covered by Exp 2.2]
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
