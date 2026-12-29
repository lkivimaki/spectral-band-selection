#!/bin/bash
#SBATCH --job-name=beam_stab_k12
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=192G
#SBATCH --array=0-7
#SBATCH --output=logs/stage4/beam_stab_k12_%A_%a.out
#SBATCH --error=logs/stage4/beam_stab_k12_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/exp2

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Prevent BLAS thread oversubscription across 128 joblib worker processes.
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 3-seed beam-search band-selection stability check (seed=42 already completed in beam_*_k20_seed42.json;
# this array runs seeds 101 and 202 through k=1..12 across all 4 {LGBM, RF} x {VNIR-only, VNIR+SWIR} arms).
# Verified computational sizing (from bench_lgb_*.json & k20_seed42 timings):
#   - 128 CPUs: verified scaling sweet spot (64->128 = 1.86x speedup; 128->256 drops to 1.39x).
#   - 192G RAM: 1.5 GB/core (zero memory BU surcharge; >3x margin for 128 joblib workers ~45-55 GB peak).
#   - 02:00:00: ~4x safety margin (expected 14-32 min per task).
MODELS=(lgbm lgbm lgbm lgbm rf rf rf rf)
MODES=(vnir_only vnir_only vnir_swir vnir_swir vnir_only vnir_only vnir_swir vnir_swir)
SEEDS=(101 202 101 202 101 202 101 202)

IDX=${SLURM_ARRAY_TASK_ID}
MODEL=${MODELS[$IDX]}
MODE=${MODES[$IDX]}
SEED=${SEEDS[$IDX]}

if [[ "${MODEL}" == "lgbm" ]]; then
  python src/roihu_exp2_beam.py \
    --mode "${MODE}" \
    --seed "${SEED}" \
    --beam-width 10 \
    --max-k 12 \
    --n-jobs "${SLURM_CPUS_PER_TASK}" \
    --output-json "results/roihu/exp2/beam_${MODE}_k12_seed${SEED}.json"
else
  python src/roihu_exp2_beam_rf.py \
    --mode "${MODE}" \
    --k 12 \
    --beam-width 10 \
    --subsample 150000 \
    --val-subsample 150000 \
    --n-estimators 50 \
    --max-depth 15 \
    --max-samples 0.5 \
    --class-weight balanced \
    --seed "${SEED}" \
    --n-jobs "${SLURM_CPUS_PER_TASK}" \
    --out "results/roihu/exp2/beam_rf_${MODE}_k12_seed${SEED}.json"
fi
