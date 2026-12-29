#!/bin/bash
#SBATCH --job-name=tune_s2srf_multi
#SBATCH --account=project_2023299
#SBATCH --partition=small
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --array=0-5
#SBATCH --output=logs/stage4/tune_s2srf_multi_%A_%a.out
#SBATCH --error=logs/stage4/tune_s2srf_multi_%A_%a.err

set -euo pipefail

cd /scratch/project_2023299/spectral_band_selection
mkdir -p logs/stage4 results/roihu/tune_s2_srf_multi

module load python-data/3.12-14.10
source /projappl/project_2023299/venv_cpu/bin/activate

# Equal-budget k-scaled Optuna tuning (Trial 0 + 35 TPE = 36 trials, 300k train, 100% val, seed=42)
# matching Exp 2.3 (roihu_tune_intersection.py) identically for the 3 full intact ESA Sentinel-2A
# SRF baselines: 8-band VNIR (B2-B8A), 9-band L2A Land (B2-B8A, B12), 11-band All-Intact (B1-B9, B12).
# Conservative overnight sizing: 24 CPUs, 64G RAM, 04:00:00 (historical k=10 LGBM max was 90.7m at 16c).
PRESETS=(s2_srf_vnir8 s2_srf_land9 s2_srf_all11 s2_srf_vnir8 s2_srf_land9 s2_srf_all11)
MODELS=(lgbm lgbm lgbm rf rf rf)

IDX=${SLURM_ARRAY_TASK_ID}
PRESET=${PRESETS[$IDX]}
MODEL=${MODELS[$IDX]}

python src/roihu_s2_srf_tune.py \
  --s2-preset "${PRESET}" \
  --model "${MODEL}" \
  --n-trials 35 \
  --train-size 300000 \
  --seed 42 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --output-json "results/roihu/tune_s2_srf_multi/${MODEL}_${PRESET}_tuned.json"
