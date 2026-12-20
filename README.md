# Optimizing Spectral Band Selection for Low-Cost Multispectral Crop Classification

Reproducible Python pipeline for the Bachelor's thesis *"Optimizing Spectral Band Selection for Low-Cost Multispectral Crop Classification Using Machine Learning"* (SAMK, 2026) using the **SpectralEarth EnMAP-EuroCrops** hyperspectral benchmark (1,800 patches, 202 bands, 15 European crop classes).

> **Data Licensing Note:** Raw EnMAP GeoTIFFs (`data/`) and the reference SpectralEarth archive (`ref_spectral_earth/`) are excluded from Git via `.gitignore` in accordance with DLR EnMAP terms (`Contains modified EnMAP data © DLR [2022–2024]`).
>
> **AI Assistance Note:** AI tools (Google Gemini / Antigravity CLI) assisted in writing, debugging, and refactoring these Python experiment and plotting scripts; all code, outputs, and figures were reviewed, executed, and verified by the author.

---

## Folder Structure

```text
spectral_band_selection/
├── metadata/                 # Verified EnMAP wavelengths/FWHMs, HCAT2, official splits & 15 classes
├── results/                  # Verified JSON & CSV experiment outputs
├── figures/                  # Publication-ready 300-DPI PNG figures for the thesis
└── src/
    ├── utils.py                              # Shared paths, cache loader, RF/LightGBM factories & metrics
    ├── inspect_dataset.py                    # Step 2: Initial GeoTIFF structure & label audit
    ├── verify_classes_and_splits.py          # Step 3: Verify 15 official EuroCrops classes & splits
    ├── prepare_pixel_cache.py                # Step 4a: Overlap/nodata check & fast .npz pixel cache
    ├── plot_eda.py                           # Step 4b: Mean 15-crop spectra & sample RGB+mask figures
    ├── exp1_baseline_and_curve.py            # RQ1: 202-band baseline & 202 -> 3 band reduction curve
    ├── exp2_optimal_3bands_and_baselines.py  # RQ2 & RQ3: Top-100 Beam Search (VNIR+SWIR vs VNIR-only) & baselines
    ├── exp4_fwhm_simulation.py               # RQ4: Gaussian optical filter FWHM sensitivity (9.3 -> 100 nm)
    └── plot_results.py                       # Regenerate all 6 experiment figures from results/*.json
```

---

## Reproducing the Pipeline (Windows `cmd`)

1. **Create & activate Python 3.12 virtual environment:**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   pip install numpy scipy pandas scikit-learn lightgbm rasterio matplotlib tqdm
   ```
2. **Place & extract `enmap_eurocrops.tar.gz`** into `data/enmap_eurocrops/`.
3. **Run the pipeline in order:**
   ```cmd
   python src\prepare_pixel_cache.py
   python src\plot_eda.py
   python src\exp1_baseline_and_curve.py
   python src\exp2_optimal_3bands_and_baselines.py
   python src\exp4_fwhm_simulation.py
   python src\plot_results.py
   ```
