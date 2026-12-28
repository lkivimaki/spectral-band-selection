# Optimizing Spectral Band Selection for Low-Cost Multispectral Crop Classification

Reproducible Python and SLURM pipeline for the Bachelor's thesis *"Optimizing Spectral Band Selection for Low-Cost Multispectral Crop Classification Using Machine Learning"* (SAMK, 2026) using the **SpectralEarth EnMAP-EuroCrops** hyperspectral benchmark (1,800 patches, 202 bands, 15 European crop classes, 5,198,268 valid crop pixels).

**Data Licensing Note:** Raw EnMAP GeoTIFFs (`data/`), `.npz` pixel caches, SLURM logs (`logs/`), and the reference SpectralEarth archive (`ref_spectral_earth/`) are excluded from Git via `.gitignore` in accordance with DLR EnMAP terms (`Contains modified EnMAP data © DLR [2022–2024]`).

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
    ├── utils.py                      # Local preprocessing paths, cache loader & metrics
    ├── roihu_utils.py                # Shared Roihu HPC data loader, RF/LightGBM factories & metrics
    ├── s2_srf.py                     # Official ESA Sentinel-2A SRF integration on native EnMAP detectors
    ├── inspect_dataset.py            # Initial GeoTIFF structure & label audit
    ├── verify_classes_and_splits.py  # Verify 15 official EuroCrops classes & splits
    ├── prepare_pixel_cache.py        # Overlap/nodata check & fast .npz pixel cache generation
    ├── plot_eda.py                   # Mean 15-crop spectra & sample RGB+mask figures
    ├── roihu_exp1_task.py            # Exp 1: 202 -> 3 spectral band reduction (LightGBM Gain & RF MDI)
    ├── roihu_exp2_beam.py            # Exp 2: LightGBM heuristic beam search (width 10, k = 1..20)
    ├── roihu_exp2_beam_rf.py         # Exp 2: Random Forest heuristic beam search (width 10, k = 1..20)
    ├── roihu_tune_k3.py              # Optuna TPE hyperparameter tuning (300k / 36 trials) for k = 3
    ├── roihu_tune_intersection.py    # Optuna TPE hyperparameter tuning for k = 3, 5, 10, 20 & k = 202
    ├── roihu_exp2_eval_task.py       # 5-seed full-3.63M evaluation of beam, proxy & random subsets
    ├── roihu_s2_srf_tune.py          # Optuna TPE tuning for official ESA Sentinel-2A SRF baselines
    ├── roihu_s2_srf_eval.py          # 5-seed full-3.63M evaluation of ESA Sentinel-2A SRF baselines
    ├── roihu_exp4_fwhm_task.py       # Exp 4: Gaussian bandpass FWHM simulation (native to 100 nm)
    ├── roihu_exp5_preds.py           # Export test prediction vectors for spatial error analysis
    ├── roihu_export_preds_suite.py   # Export test prediction vectors for patch-level significance tests
    ├── aggregate_and_plot_roihu.py   # Aggregate all Roihu JSONs into thesis tables & 300-DPI figures
    ├── eval_patch_significance.py    # Cluster bootstrap (2,000 resamples) & Wilcoxon signed-rank tests
    └── exp5_spatial_error_analysis.py# Exp 5: Field interior vs. border pixel error analysis & maps
```

---

## Reproducing the Pipeline

1. **Create & activate Python 3.12 virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Download & extract `enmap_eurocrops.tar.gz`** into `data/enmap_eurocrops/`.
3. **Run local preprocessing & EDA:**
   ```powershell
   python src/prepare_pixel_cache.py
   python src/plot_eda.py
   ```
4. **Run HPC experiments on CSC Roihu** using the SLURM scripts in `slurm/` (for example, `bash slurm/submit_k202_pipeline.sh`).
5. **Aggregate results, run statistical/spatial analyses, and regenerate all figures locally:**
   ```powershell
   python src/aggregate_and_plot_roihu.py
   python src/eval_patch_significance.py
   python src/exp5_spatial_error_analysis.py
   ```
