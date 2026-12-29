#!/bin/bash
#SBATCH --job-name=exp2_1_beam_k20
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=192G
#SBATCH --array=0-3
#SBATCH --output=logs/exp2/beam_k20_%A_%a.out
#SBATCH --error=logs/exp2/beam_k20_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/exp2 results/roihu/exp2

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Prevent BLAS thread oversubscription across joblib worker processes.
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Exp 2.1: Primary width-10 beam searches through k=1..20 (seed=42)
# across {LGBM, RF} x {VNIR-only (91 bands), VNIR+SWIR (202 bands)}.
MODELS=(lgbm lgbm rf rf)
MODES=(vnir_only vnir_swir vnir_only vnir_swir)

IDX=${SLURM_ARRAY_TASK_ID}
MODEL=${MODELS[$IDX]}
MODE=${MODES[$IDX]}

if [[ "${MODEL}" == "lgbm" ]]; then
  python src/roihu_exp2_beam.py \
    --mode "${MODE}" \
    --seed 42 \
    --beam-width 10 \
    --max-k 20 \
    --n-jobs "${SLURM_CPUS_PER_TASK}" \
    --output-json "results/roihu/exp2/beam_${MODE}_k20_seed42.json"
else
  python src/roihu_exp2_beam_rf.py \
    --mode "${MODE}" \
    --k 20 \
    --beam-width 10 \
    --subsample 150000 \
    --val-subsample 150000 \
    --n-estimators 50 \
    --max-depth 15 \
    --max-samples 0.5 \
    --class-weight balanced \
    --seed 42 \
    --n-jobs "${SLURM_CPUS_PER_TASK}" \
    --out "results/roihu/exp2/beam_rf_${MODE}_k20_seed42.json"
fi
