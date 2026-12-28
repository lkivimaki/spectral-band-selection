#!/bin/bash
#SBATCH --job-name=tune_k3_rand
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --array=0-19
#SBATCH --output=logs/stage4/tune_k3_rand_%A_%a.out
#SBATCH --error=logs/stage4/tune_k3_rand_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/tune_k3_random

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Equal-budget k=3 Optuna tuning (36 trials = Trial 0 + 35 TPE, 300k train, 100% val, seed=42)
# for 5 deterministic random VNIR-only triplets + 5 random VNIR+SWIR triplets (np.random.default_rng(42)).
# Tasks 0-9: LGBM (~20-25m); Tasks 10-19: RF (~4-6m). Conservative 24 CPUs / 64G / 03:00:00.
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

python src/roihu_tune_k3.py \
  --band-indices "${BAND}" \
  --model "${MODEL}" \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/tune_k3_random/${MODEL}_k3_${NAME}_tuned.json"
