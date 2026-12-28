#!/bin/bash
# Master k=202 Unified Roihu Equalization Rerun Launcher (Dec 28, 10:00 EET)
# Chains every k=202-dependent job via --dependency=afterok (134 tasks total).
#
# Usage (from /scratch/project_2023299/spectral_band_selection on Roihu):
#   bash slurm/submit_k202_pipeline.sh

set -euo pipefail

mkdir -p logs/roihu

echo "=== Submitting k=202 Unified Equalization Rerun (300k / 36 Optuna trials for k=202) ==="

# Wave 0: Re-tune k=202 (LGBM + RF) & independent beam_vnir_k10 preds for Table 7
J_TUNE_K202=$(sbatch --parsable slurm/exp0_tune_k202.sh)
J_PREDS_VK10=$(sbatch --parsable slurm/exp5_preds_beam_vnir_k10.sh)
echo "Wave 0: tune_k202=${J_TUNE_K202} (2 tasks), preds_beam_vnir_k10=${J_PREDS_VK10} (2 tasks)"

# Wave 1: Full 3.63M x 5-seed k=202 (new rankings) + Exp 5 202-band seed=42 preds
J_EXP1_K202=$(sbatch --parsable --dependency=afterok:${J_TUNE_K202} slurm/exp1_k202.sh)
J_EXP5_K202=$(sbatch --parsable --dependency=afterok:${J_TUNE_K202} slurm/exp5_preds_k202.sh)
echo "Wave 1 (after ${J_TUNE_K202}): exp1_k202=${J_EXP1_K202} (10 tasks), exp5_preds_k202=${J_EXP5_K202} (2 tasks)"

# Wave 2: Exp 1 pruned curve (k=100..3) + Exp 2.3 Own-Importance re-tuning (k=3,5,10,20)
J_EXP1_PRUNED=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202} slurm/exp1_pruned.sh)
J_TUNE_IMP=$(sbatch --parsable --dependency=afterok:${J_EXP1_K202} slurm/exp2_3_tune_importance.sh)
echo "Wave 2 (after ${J_EXP1_K202}): exp1_pruned=${J_EXP1_PRUNED} (70 tasks), tune_int_imp=${J_TUNE_IMP} (8 tasks)"

# Wave 3: Exp 2.3 Own-Importance full 3.63M x 5-seed evaluation (k=3,5,10,20)
J_EVAL_IMP=$(sbatch --parsable --dependency=afterok:${J_TUNE_IMP} slurm/exp2_3_eval_importance.sh)
echo "Wave 3 (after ${J_TUNE_IMP}): eval_int_imp=${J_EVAL_IMP} (40 tasks)"

echo "=== All 134 k=202 Unified tasks queued! Monitor with: squeue -u \$USER ==="
