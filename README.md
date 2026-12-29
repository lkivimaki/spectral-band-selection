# Optimizing Spectral Band Selection for Low-Cost Multispectral Crop Classification

Reproducible Python and SLURM pipeline for the Bachelor's thesis *"Optimizing Spectral Band Selection for Low-Cost Multispectral Crop Classification Using Machine Learning"* (SAMK, 2026) using the **SpectralEarth EnMAP-EuroCrops** hyperspectral benchmark (1,800 patches, 202 bands, 15 European crop classes, 5,198,268 valid crop pixels).

**Data Licensing Note:** Raw EnMAP GeoTIFFs (`data/`), `.npz` pixel caches, SLURM logs (`logs/`), and the reference SpectralEarth archive (`ref_spectral_earth/`) are excluded from Git via `.gitignore` in accordance with DLR EnMAP terms (`Contains modified EnMAP data © DLR [2022-2024]`).

**AI Assistance Note:** AI tools (Google Gemini / Antigravity CLI) assisted in writing, debugging, refactoring, and documenting these Python and SLURM scripts; all code, outputs, and figures were reviewed, executed, and verified by the author.

---

## Folder Structure

```text
spectral_band_selection/
├── metadata/                 # Verified EnMAP wavelengths/FWHMs/detectors, ESA S2A SRFs, HCAT2 & splits
├── results/                  # Verified JSON & CSV experiment outputs (results/roihu/, results/final_tables/)
├── figures/                  # Publication-ready 300-DPI PNG figures for the thesis
├── slurm/                    # CSC Roihu HPC SLURM job scripts (including submit_k202_pipeline.sh)
└── src/
    # Shared Utilities & Spectral Modeling
    ├── utils.py                       # Local preprocessing paths, cache loader & metrics
    ├── roihu_utils.py                 # Shared HPC data loader, RF/LightGBM factories & metrics
    ├── s2_srf.py                      # Official ESA Sentinel-2A SRF integration on native EnMAP detectors
    ├── exp4_fwhm_simulation.py        # Gaussian bandpass filter matrix helper (strict <= 1,000 nm Si-CMOS cutoff)
    # Local Data Preparation & Exploratory Analysis
    ├── inspect_dataset.py             # Initial GeoTIFF structure & label audit
    ├── verify_classes_and_splits.py   # Verify 15 official EuroCrops classes & splits
    ├── prepare_pixel_cache.py         # Overlap/nodata check & fast .npz pixel cache generation
    ├── plot_eda.py                    # Mean 15-crop spectra & sample RGB+mask figures
    # HPC Experiments (Experiments 1–5)
    ├── roihu_exp1_task.py             # Exp 1: 202 -> 3 spectral band reduction (LightGBM Gain & RF MDI)
    ├── roihu_exp2_beam.py             # Exp 2.1: LightGBM heuristic beam search (width 10, k = 1..20)
    ├── roihu_exp2_beam_rf.py          # Exp 2.1: Random Forest heuristic beam search (width 10, k = 1..20)
    ├── roihu_tune_k3.py               # Exp 2.2: Optuna TPE hyperparameter tuning (300k / 36 trials) for k = 3
    ├── roihu_tune_intersection.py     # Exp 1 / 2.3: Optuna TPE tuning (300k / 36 trials) for k = 3, 5, 10, 20 & 202
    ├── roihu_exp2_eval_task.py        # Exp 2.2 / 2.3: 5-seed full-3.63M evaluation of beam, proxy & random subsets
    ├── roihu_s2_srf_tune.py           # Exp 2.2: Optuna TPE tuning for official ESA Sentinel-2A SRF baselines
    ├── roihu_s2_srf_eval.py           # Exp 2.2: 5-seed full-3.63M evaluation of ESA Sentinel-2A SRF baselines
    ├── roihu_exp4_fwhm_task.py        # Exp 4: Gaussian bandpass FWHM simulation (native to 100 nm, k = 3 & k = 5)
    ├── roihu_exp5_preds.py            # Exp 5: Export 202-band & 3-band seed=42 test prediction vectors
    ├── roihu_export_preds_suite.py    # Exp 5: Export seed=42 test prediction vectors for paired significance tests
    ├── roihu_probe_eval_scaling.py    # HPC utility: CPU-scaling benchmark for 3.63M model evaluation
    ├── roihu_probe_tune_scaling.py    # HPC utility: CPU-scaling benchmark for Optuna tuning
    # Local Aggregation, Significance Tests & Figures
    ├── aggregate_and_plot_roihu.py    # Aggregate all Roihu JSONs into thesis CSV tables & 300-DPI figures
    ├── eval_patch_significance.py     # 357-patch cluster bootstrap (B = 2,000), Wilcoxon & McNemar tests
    └── exp5_spatial_error_analysis.py # Exp 5: 360-patch field interior vs. border error analysis & maps
```

---

## Full End-to-End Reproduction

### 1. Environment Setup
Create and activate a Python 3.12 virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Preparation & Local EDA
Download and extract the SpectralEarth `enmap_eurocrops.tar.gz` archive into `data/enmap_eurocrops/` (with `enmap/` and `eurocrops/` subdirectories), then verify splits and build the pixel cache (`data/pixel_cache/{train,val,test}.npz`):

```bash
python src/inspect_dataset.py
python src/verify_classes_and_splits.py
python src/prepare_pixel_cache.py
python src/plot_eda.py
```

### 3. HPC Experiments (Experiments 1–5)
All Python scripts in `src/` use relative paths and accept `--n-jobs` directly, so they can run on any Linux/Windows workstation or HPC cluster.

**Adapting SLURM scripts to another cluster:** The job wrappers in `slurm/*.sh` target CSC Roihu (`--account=project_2023299`, `--partition=small`, `/scratch/project_2023299/spectral_band_selection`, and `venv_cpu`). Update those header lines for your own SLURM cluster, or invoke the underlying `src/roihu_*.py` scripts directly.

| Experiment | What It Runs | Entry Script / Command |
| :--- | :--- | :--- |
| **Exp 1: Band-Count Reduction (`202 -> 3`)** | Equal-budget `k = 202` Optuna tuning (`300k / 36` trials), 5-seed `k = 202` baseline + importance rankings, and `202 -> 3` pruning curve (also chains Exp 2.3 own-importance tuning/eval and `k = 202` / `beam_vnir_k10` Exp 5 prediction exports; 134 tasks total) | `bash slurm/submit_k202_pipeline.sh` |
| **Exp 2.1: Heuristic Beam Search & 3-Seed Stability** | Width-10 beam search (`k = 1..20`, `seed = 42`, VNIR-only & VNIR+SWIR) for LightGBM and Random Forest, plus 3-seed repeatability check (`k = 1..12`, seeds `101, 202`) | `sbatch slurm/exp2_1_beam_k20.sh` and `sbatch slurm/exp2_1_beam_stability_k12.sh` |
| **Exp 2.2: 3-Band Cross-Matrix & Baselines** | Equal-budget Optuna tuning + `3.63M x 5 seeds` evaluation of all four 3-band beam subsets, narrow Sentinel-2 proxies, official ESA Sentinel-2A SRF `k = 3` (RGB/CIR/RE) & multi-band (`8/9/11`) benchmarks, and 10 random 3-band triplets | `slurm/exp2_2_tune_k3_main.sh` -> `slurm/exp2_2_eval_k3_main.sh`; `slurm/exp2_2_tune_k3_rf_beam.sh` -> `slurm/exp2_2_eval_k3_rf_beam.sh`; `slurm/exp2_2_tune_k3_s2_srf.sh` -> `slurm/exp2_2_eval_k3_s2_srf.sh`; `slurm/exp2_2_tune_s2_srf_multi.sh` -> `slurm/exp2_2_eval_s2_srf_multi.sh`; `slurm/exp2_2_tune_k3_random.sh` -> `slurm/exp2_2_eval_k3_random.sh` |
| **Exp 2.3: Scalability (`k = 3, 5, 10, 20`)** | Equal-budget tuning + `3.63M x 5 seeds` comparison of Own Importance (in `submit_k202_pipeline.sh`), Own Beam (VNIR-only), and Own Beam (VNIR+SWIR) | `slurm/exp2_3_tune_beam.sh` -> `slurm/exp2_3_eval_beam.sh` (plus `slurm/exp2_3_tune_importance.sh` -> `slurm/exp2_3_eval_importance.sh` via `submit_k202_pipeline.sh`) |
| **Exp 4: Optical Filter FWHM Sensitivity** | Gaussian bandpass filter sweep (`Native..100 nm`, `3.63M x 5 seeds`, strict `<= 1,000 nm` Si-CMOS cutoff) on locked `k = 3` and LightGBM `k = 5` VNIR-only subsets | `sbatch slurm/exp4_fwhm_k3.sh` and `sbatch slurm/exp4_fwhm_k5.sh` |
| **Exp 5 & Significance Prediction Exports** | Export full-test `seed = 42` prediction vectors (`pred_*_seed42.npy.gz`) for interior-vs-border spatial error analysis and 357-patch paired significance tests | `slurm/exp5_preds_k3.sh`, `slurm/exp5_preds_suite_beam.sh`, `slurm/exp5_preds_suite_s2_srf.sh` (plus `slurm/exp5_preds_k202.sh` & `slurm/exp5_preds_beam_vnir_k10.sh` via `submit_k202_pipeline.sh`) |

### 4. Local Aggregation, Significance Tests, Spatial Error Analysis & Figures
After all HPC JSONs and gzipped prediction vectors (`results/roihu/`) are synced locally, run:

```bash
python src/aggregate_and_plot_roihu.py
python src/eval_patch_significance.py
python src/exp5_spatial_error_analysis.py --preds-dir results/roihu/exp5
```

This regenerates all 11 CSV summary tables in `results/final_tables/`, statistical test outputs in `results/patch_significance.json`, spatial error metrics in `results/exp5_spatial_error.json`, and all 300-DPI figures in `figures/`.
