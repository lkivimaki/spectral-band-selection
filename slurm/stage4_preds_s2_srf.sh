#!/bin/bash
#SBATCH --job-name=preds_s2_srf
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-11
#SBATCH --output=logs/stage4/preds_s2_srf_%A_%a.out
#SBATCH --error=logs/stage4/preds_s2_srf_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/exp5

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Export seed=42 test predictions (.npy.gz) for all 6 ESA S2A SRF-convolved baselines (LGBM & RF).
# Submit with --dependency=afterok:4310916:4311074.
#   Tasks 0-5  (LGBM): default --cpus-per-task=16 --mem=64G --time=01:00:00
#   Tasks 6-11 (RF):   override --cpus-per-task=64 --mem=256G --time=01:00:00
TAGS=(
  s2_srf_rgb_lgbm s2_srf_cir_lgbm s2_srf_re_lgbm s2_srf_vnir8_lgbm s2_srf_land9_lgbm s2_srf_all11_lgbm
  s2_srf_rgb_rf   s2_srf_cir_rf   s2_srf_re_rf   s2_srf_vnir8_rf   s2_srf_land9_rf   s2_srf_all11_rf
)

python src/roihu_export_preds_suite.py \
  --tag "${TAGS[$SLURM_ARRAY_TASK_ID]}" \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}"
