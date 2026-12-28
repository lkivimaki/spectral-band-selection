#!/bin/bash
#SBATCH --job-name=exp4_fwhm_k5
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-49
#SBATCH --output=logs/stage4/exp4_fwhm_k5_%A_%a.out
#SBATCH --error=logs/stage4/exp4_fwhm_k5_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/exp4_fwhm_k5

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Experiment 4 extension: FWHM sensitivity on locked k=5 VNIR-only beam winner [5,53,57,76,99]
# (444.5, 706.4, 734.4, 879.4, 993.1 nm; hard <= 1,000 nm Si-CMOS cutoff, 3.63M x 5 seeds).
#   Tasks 0-24  (LGBM): default --cpus-per-task=16 --mem=64G --time=01:00:00
#   Tasks 25-49 (RF):   override --cpus-per-task=64 --mem=256G --time=01:00:00
FWHMS=(native 20 30 50 100)
SEEDS=(42 101 202 303 404)

if (( SLURM_ARRAY_TASK_ID < 25 )); then
  MODEL="lgbm"
  LOCAL_ID=${SLURM_ARRAY_TASK_ID}
  PARAMS="results/roihu/tune_intersection/lgbm_beam_vnir_only_k5_tuned.json"
else
  MODEL="rf"
  LOCAL_ID=$(( SLURM_ARRAY_TASK_ID - 25 ))
  PARAMS="results/roihu/tune_intersection/rf_beam_vnir_only_k5_tuned.json"
fi

FWHM_IDX=$(( LOCAL_ID / 5 ))
SEED_IDX=$(( LOCAL_ID % 5 ))
FWHM=${FWHMS[$FWHM_IDX]}
SEED=${SEEDS[$SEED_IDX]}

python src/roihu_exp4_fwhm_task.py \
  --band-indices "5,53,57,76,99" \
  --fwhm "${FWHM}" \
  --model "${MODEL}" \
  --seed "${SEED}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --params-json "${PARAMS}" \
  --output-json "results/roihu/exp4_fwhm_k5/${MODEL}_k5_fwhm${FWHM}_seed${SEED}.json"
