#!/bin/bash
#SBATCH --job-name=preds_existing
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-11
#SBATCH --output=logs/stage4/preds_existing_%A_%a.out
#SBATCH --error=logs/stage4/preds_existing_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/exp5

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Export seed=42 test predictions (.npy.gz) for already-tuned narrow-band baselines & Exp 2.3 checkpoints.
#   Tasks 0-5  (LGBM): default --cpus-per-task=16 --mem=64G --time=01:00:00
#   Tasks 6-11 (RF):   override --cpus-per-task=64 --mem=256G --time=01:00:00
TAGS=(
  s2_rgb_lgbm s2_cir_lgbm s2_re_lgbm beam_vnir_k5_lgbm beam_vs_k10_lgbm beam_vs_k20_lgbm
  s2_rgb_rf   s2_cir_rf   s2_re_rf   beam_vnir_k5_rf   beam_vs_k10_rf   beam_vs_k20_rf
)

python src/roihu_export_preds_suite.py \
  --tag "${TAGS[$SLURM_ARRAY_TASK_ID]}" \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}"
