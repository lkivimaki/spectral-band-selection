#!/bin/bash
# Master k=202 Unified Roihu Equalization Rerun Launcher
# Runs LGBM and RF as TWO 100% INDEPENDENT parallel dependency chains (134 tasks total),
# sized from Roihu CPU scaling probes and verified Dec 28 MaxRSS / runtime logs.
#
# Usage (from /scratch/project_2023299/spectral_band_selection on Roihu):
#   bash slurm/submit_k202_pipeline.sh

set -euo pipefail

mkdir -p logs/roihu

echo "=== Submitting k=202 Unified Equalization Rerun (Decoupled LGBM & RF Chains, 134 tasks) ==="

# ------------------------------------------------------------------------------
# Independent Table 7 predictions (runs immediately alongside Wave 0)
# ------------------------------------------------------------------------------
J_VK10_LGB=$(sbatch --parsable \
  --job-name=preds_vk10_lgb --array=0 \
  --cpus-per-task=16 --mem=64G --time=01:00:00 \
  slurm/exp5_preds_beam_vnir_k10.sh)
J_VK10_RF=$(sbatch --parsable \
  --job-name=preds_vk10_rf --array=1 \
  --cpus-per-task=64 --mem=96G --time=01:00:00 \
  slurm/exp5_preds_beam_vnir_k10.sh)
echo "Aux (Table 7 beam_vnir_k10): lgb=${J_VK10_LGB} (16c/64G), rf=${J_VK10_RF} (64c/96G)"

# ==============================================================================
# CHAIN A: LightGBM (66 tasks)
# ==============================================================================
# Wave 0: k=202 Optuna tuning (300k / 36 trials; 32c optimal for k=202 hist+pred)
J_TUNE_LGB=$(sbatch --parsable \
  --job-name=tune_k202_lgb --array=0 \
  --cpus-per-task=32 --mem=64G --time=06:00:00 \
  slurm/exp0_tune_k202.sh)

# Wave 1: Full 3.63M x 5-seed k=202 + Exp 5 seed=42 preds (~20-40 min at 32c)
J_EXP1_K202_LGB=$(sbatch --parsable --dependency=afterok:${J_TUNE_LGB} \
  --job-name=exp1_k202_lgb --array=0-4 \
  --cpus-per-task=32 --mem=64G --time=02:00:00 \
  slurm/exp1_k202.sh)
J_EXP5_K202_LGB=$(sbatch --parsable --dependency=afterok:${J_TUNE_LGB} \
  --job-name=exp5_k202_lgb --array=0 \
  --cpus-per-task=32 --mem=64G --time=02:00:00 \
  slurm/exp5_preds_k202.sh)

# Wave 2: Exp 1 pruned (k=100,50 @ 32c; k=20..3 @ 16c) + Own-Imp tune (k=3,5,10 @ 24c; k=20 @ 48c)
J_EXP1_PRUNED_LGB_HI=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_LGB} \
  --job-name=exp1_lgb_hi --array=0-9 \
  --cpus-per-task=32 --mem=64G --time=01:30:00 \
  slurm/exp1_pruned.sh)
J_EXP1_PRUNED_LGB_LO=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_LGB} \
  --job-name=exp1_lgb_lo --array=10-34 \
  --cpus-per-task=16 --mem=64G --time=01:00:00 \
  slurm/exp1_pruned.sh)
J_TUNE_IMP_LGB_LO=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_LGB} \
  --job-name=tune_imp_lgb --array=0-2 \
  --cpus-per-task=24 --mem=64G --time=02:30:00 \
  slurm/exp2_3_tune_importance.sh)
J_TUNE_IMP_LGB_K20=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_LGB} \
  --job-name=tune_imp_k20 --array=3 \
  --cpus-per-task=48 --mem=64G --time=03:00:00 \
  slurm/exp2_3_tune_importance.sh)

# Wave 3: Exp 2.3 Own-Imp full 3.63M x 5-seed eval (k=3,5,10,20 @ 16c/64G)
J_EVAL_IMP_LGB_LO=$(sbatch --parsable --dependency=afterok:${J_TUNE_IMP_LGB_LO} \
  --job-name=eval_imp_lgb --array=0-14 \
  --cpus-per-task=16 --mem=64G --time=00:40:00 \
  slurm/exp2_3_eval_importance.sh)
J_EVAL_IMP_LGB_K20=$(sbatch --parsable --dependency=afterok:${J_TUNE_IMP_LGB_K20} \
  --job-name=eval_imp_k20 --array=15-19 \
  --cpus-per-task=16 --mem=64G --time=00:40:00 \
  slurm/exp2_3_eval_importance.sh)

echo "LGBM Chain: W0=${J_TUNE_LGB} -> W1=${J_EXP1_K202_LGB},${J_EXP5_K202_LGB} -> W2=${J_EXP1_PRUNED_LGB_HI},${J_EXP1_PRUNED_LGB_LO},${J_TUNE_IMP_LGB_LO},${J_TUNE_IMP_LGB_K20} -> W3=${J_EVAL_IMP_LGB_LO},${J_EVAL_IMP_LGB_K20}"

# ==============================================================================
# CHAIN B: Random Forest (66 tasks, verified Dec 28 MaxRSS & scaling tiers)
# ==============================================================================
# Wave 0: k=202 Optuna tuning (300k / 36 trials; 64c ~1.93x faster than 32c, 64G RAM)
J_TUNE_RF=$(sbatch --parsable \
  --job-name=tune_k202_rf --array=1 \
  --cpus-per-task=64 --mem=64G --time=04:00:00 \
  slurm/exp0_tune_k202.sh)

# Wave 1: Full 3.63M x 5-seed k=202 + Exp 5 seed=42 preds (~50 min, ~48G MaxRSS)
J_EXP1_K202_RF=$(sbatch --parsable --dependency=afterok:${J_TUNE_RF} \
  --job-name=exp1_k202_rf --array=5-9 \
  --cpus-per-task=64 --mem=160G --time=02:30:00 \
  slurm/exp1_k202.sh)
J_EXP5_K202_RF=$(sbatch --parsable --dependency=afterok:${J_TUNE_RF} \
  --job-name=exp5_k202_rf --array=1 \
  --cpus-per-task=64 --mem=160G --time=02:30:00 \
  slurm/exp5_preds_k202.sh)

# Wave 2: Exp 1 pruned (k=100,50 @ 64c/96G; k=20..3 @ 32c/96G) + Own-Imp tune (64c/64G)
J_EXP1_PRUNED_RF_HI=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_RF} \
  --job-name=exp1_rf_hi --array=35-44 \
  --cpus-per-task=64 --mem=96G --time=01:15:00 \
  slurm/exp1_pruned.sh)
J_EXP1_PRUNED_RF_MED=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_RF} \
  --job-name=exp1_rf_med --array=45-54 \
  --cpus-per-task=32 --mem=96G --time=00:40:00 \
  slurm/exp1_pruned.sh)
J_EXP1_PRUNED_RF_LO=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_RF} \
  --job-name=exp1_rf_lo --array=55-69 \
  --cpus-per-task=32 --mem=96G --time=00:30:00 \
  slurm/exp1_pruned.sh)
J_TUNE_IMP_RF=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202_RF} \
  --job-name=tune_imp_rf --array=4-7 \
  --cpus-per-task=64 --mem=64G --time=01:00:00 \
  slurm/exp2_3_tune_importance.sh)

# Wave 3: Exp 2.3 Own-Imp full 3.63M x 5-seed eval (k=3,5,20 @ 32c/96G; k=10 @ 32c/128G)
J_EVAL_IMP_RF_A=$(sbatch --parsable --dependency=afterok:${J_TUNE_IMP_RF} \
  --job-name=eval_imp_rf_a --array=20-29,35-39 \
  --cpus-per-task=32 --mem=96G --time=00:30:00 \
  slurm/exp2_3_eval_importance.sh)
J_EVAL_IMP_RF_K10=$(sbatch --parsable --dependency=afterok:${J_TUNE_IMP_RF} \
  --job-name=eval_imp_rf_k10 --array=30-34 \
  --cpus-per-task=32 --mem=128G --time=00:30:00 \
  slurm/exp2_3_eval_importance.sh)

echo "RF   Chain: W0=${J_TUNE_RF} -> W1=${J_EXP1_K202_RF},${J_EXP5_K202_RF} -> W2=${J_EXP1_PRUNED_RF_HI},${J_EXP1_PRUNED_RF_MED},${J_EXP1_PRUNED_RF_LO},${J_TUNE_IMP_RF} -> W3=${J_EVAL_IMP_RF_A},${J_EVAL_IMP_RF_K10}"
echo "=== All 134 k=202 Unified tasks queued across 2 parallel chains! Monitor with: squeue -u \$USER ==="
