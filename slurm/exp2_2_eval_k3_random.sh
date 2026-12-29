#!/bin/bash
#SBATCH --job-name=eval_k3_rand
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-19
#SBATCH --output=logs/stage4/eval_k3_rand_%A_%a.out
#SBATCH --error=logs/stage4/eval_k3_rand_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/exp2_eval_random

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Full 3.63M evaluation (seed=42, --save-cm) of all 10 fairly-tuned random 3-band triplets
# (5 random VNIR-only + 5 random VNIR+SWIR) on both LGBM and RF.
#   Tasks 0-9   (LGBM): default --cpus-per-task=16 --mem=64G --time=01:00:00
#   Tasks 10-19 (RF):   override --cpus-per-task=64 --mem=256G --time=01:00:00
NAMES=(
  rand_vnir_1 rand_vnir_2 rand_vnir_3 rand_vnir_4 rand_vnir_5
  rand_all_1  rand_all_2  rand_all_3  rand_all_4  rand_all_5
)
BANDS=(
  "7,59,69"    "7,63,76"    "46,66,94"   "11,46,69"   "16,33,44"
  "80,128,166" "18,45,90"   "12,167,172" "33,141,152" "89,180,194"
)

if (( SLURM_ARRAY_TASK_ID < 10 )); then
  MODEL="lgbm"
  IDX=${SLURM_ARRAY_TASK_ID}
else
  MODEL="rf"
  IDX=$(( SLURM_ARRAY_TASK_ID - 10 ))
fi

NAME=${NAMES[$IDX]}
BAND=${BANDS[$IDX]}

python src/roihu_exp2_eval_task.py \
  --band-set-name "${NAME}" \
  --band-indices "${BAND}" \
  --model "${MODEL}" \
  --seed 42 \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --save-cm \
  --params-json "results/roihu/tune_k3_random/${MODEL}_k3_${NAME}_tuned.json" \
  --output-json "results/roihu/exp2_eval_random/${MODEL}_${NAME}_seed42.json"
