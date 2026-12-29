#!/bin/bash
#SBATCH --job-name=exp4_fwhm_k3
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-79
#SBATCH --output=logs/exp4/fwhm_k3_%A_%a.out
#SBATCH --error=logs/exp4/fwhm_k3_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/exp4 results/roihu/exp4_fwhm

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Exp 4: Optical bandpass filter FWHM sensitivity on locked 3-band VNIR-only triplet [54,57,74]
# (713.3, 734.4, 863.5 nm; strict <= 1,000 nm Si-CMOS cutoff, 3.63M x 5 seeds).
#   Tasks 0-39  (LGBM): 8 FWHMs x 5 seeds
#   Tasks 40-79 (RF):   8 FWHMs x 5 seeds
FWHMS=(native 20 30 40 50 60 80 100)
SEEDS=(42 101 202 303 404)

if (( SLURM_ARRAY_TASK_ID < 40 )); then
  MODEL="lgbm"
  LOCAL_ID=${SLURM_ARRAY_TASK_ID}
  PARAMS="results/roihu/tune_k3/lgbm_k3_vnir_tuned.json"
else
  MODEL="rf"
  LOCAL_ID=$(( SLURM_ARRAY_TASK_ID - 40 ))
  PARAMS="results/roihu/tune_k3/rf_k3_vnir_tuned.json"
fi

FWHM_IDX=$(( LOCAL_ID / 5 ))
SEED_IDX=$(( LOCAL_ID % 5 ))
FWHM=${FWHMS[$FWHM_IDX]}
SEED=${SEEDS[$SEED_IDX]}

python src/roihu_exp4_fwhm_task.py \
  --band-indices "54,57,74" \
  --fwhm "${FWHM}" \
  --model "${MODEL}" \
  --seed "${SEED}" \
  --train-size 0 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --params-json "${PARAMS}" \
  --output-json "results/roihu/exp4_fwhm/${MODEL}_fwhm${FWHM}_seed${SEED}.json"
