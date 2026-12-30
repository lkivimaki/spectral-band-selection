r"""Experiment 4 (RQ4): Simulated Optical Bandpass Filter Bandwidth (FWHM) Sensitivity.

Steps:
  1. Load winning 3-band Silicon-CMOS triplet from Exp 2 (727.3, 763.5, 960.5 nm).
  2. For each target FWHM in [Native (~9.3 nm), 20, 25, 40, 50, 60, 80, 100] nm,
     build a Gaussian spectral response matrix W using quadrature kernel width
     sqrt(FWHM_target^2 - FWHM_native^2) and trapezoidal band spacing d_lambda
     (prevents double-weighting in EnMAP's 902-993 nm detector overlap).
  3. Project pixel spectra via X @ W, train LightGBM (300k) and Random Forest (300k),
     evaluate on 100% of val (516k) and test (1.05M), and save to results/.

Usage (inside activated .venv):
  python src\exp4_fwhm_simulation.py
  python src\plot_results.py   # regenerate figures
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from utils import (
    RANDOM_SEED,
    RESULTS_DIR,
    SUBSAMPLE_SIZE,
    evaluate_model,
    load_metadata,
    load_pixel_cache,
    make_lgbm,
    make_rf,
    stratified_subsample,
)


EXP2_JSON = RESULTS_DIR / "exp2_3band_results.json"
JSON_PATH = RESULTS_DIR / "exp4_fwhm_results.json"
CSV_PATH = RESULTS_DIR / "exp4_fwhm_results.csv"

TARGET_FWHMS = [None, 20, 25, 40, 50, 60, 80, 100]  # None = Native EnMAP (~9.3 nm)
FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def compute_trapezoidal_dlambda(wavelengths: np.ndarray, gap_threshold: float = 30.0) -> np.ndarray:
    """Local spectral spacing d_lambda per band (ignores water-absorption gaps > 30 nm)."""
    diffs = np.where(np.diff(wavelengths) > gap_threshold, np.nan, np.diff(wavelengths))
    dlam = np.zeros(len(wavelengths), dtype=np.float64)
    for i in range(len(wavelengths)):
        left = diffs[i - 1] if i > 0 else np.nan
        right = diffs[i] if i < len(wavelengths) - 1 else np.nan
        if not np.isnan(left) and not np.isnan(right):
            dlam[i] = 0.5 * (left + right)
        else:
            dlam[i] = left if not np.isnan(left) else (right if not np.isnan(right) else 8.0)
    return dlam


def build_filter_matrix(
    wavelengths: np.ndarray,
    native_fwhms: np.ndarray,
    dlam: np.ndarray,
    selected_indices: list[int],
    target_fwhm: float | None,
    vnir_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Build (202, 3) normalized Gaussian filter weight matrix W for target_fwhm."""
    W = np.zeros((len(wavelengths), len(selected_indices)), dtype=np.float32)
    meta = []
    allowed_mask = (wavelengths <= 1000.0) if vnir_mask is None else (vnir_mask & (wavelengths <= 1000.0))

    for col, b_idx in enumerate(selected_indices):
        cwl, nat_fwhm = float(wavelengths[b_idx]), float(native_fwhms[b_idx])
        if target_fwhm is None or target_fwhm <= nat_fwhm:
            W[b_idx, col] = 1.0
            meta.append({"center_nm": cwl, "native_fwhm_nm": nat_fwhm, "effective_fwhm_nm": nat_fwhm, "n_contributing_bands": 1})
        else:
            kernel_fwhm = math.sqrt(target_fwhm**2 - nat_fwhm**2)
            sigma = kernel_fwhm / FWHM_TO_SIGMA
            dist = np.abs(wavelengths - cwl)
            # Restrict strictly to VNIR detector bands <= 1,000 nm (no SWIR overlap leakage)
            weights = np.where(
                (dist <= 2.5 * sigma) & allowed_mask,
                np.exp(-0.5 * (dist / sigma) ** 2) * dlam,
                0.0,
            )
            weights /= weights.sum()
            W[:, col] = weights.astype(np.float32)
            contrib = np.where(weights > 0)[0]
            meta.append({
                "center_nm": cwl, "native_fwhm_nm": nat_fwhm, "kernel_fwhm_nm": round(kernel_fwhm, 3),
                "effective_fwhm_nm": float(target_fwhm), "n_contributing_bands": int(len(contrib)),
                "wavelength_span_nm": [float(wavelengths[contrib[0]]), float(wavelengths[contrib[-1]])],
            })
    return W, meta


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    rows = [
        {k: r[k] for k in ("fwhm_label", "fwhm_nm", "model", "val_macro_f1", "val_oa", "test_macro_f1", "test_oa", "train_eval_sec")}
        for r in state["runs"].values()
    ]
    if rows:
        pd.DataFrame(rows).sort_values(["model", "fwhm_nm"]).to_csv(CSV_PATH, index=False)


def main() -> None:
    t0 = time.time()
    bands_df, classes_meta = load_metadata()
    exp2 = json.loads(EXP2_JSON.read_text(encoding="utf-8"))
    win = exp2["selected_3band_sets"]["Optimal 3-Band (VNIR-only)"]
    sel_idx, cwls, nat_fwhms = win["band_indices"], win["center_wavelengths_nm"], win["native_fwhm_nm"]
    mean_nat = round(float(np.mean(nat_fwhms)), 2)

    state = {
        "config": {
            "random_seed": RANDOM_SEED, "subsample_size": SUBSAMPLE_SIZE,
            "selected_band_indices": sel_idx, "center_wavelengths_nm": cwls,
            "native_fwhms_nm": nat_fwhms, "mean_native_fwhm_nm": mean_nat,
            "class_names": [c["name"] for c in classes_meta],
        },
        "filter_details": {},
        "runs": {},
    }

    print(f"=== Experiment 4 (RQ4): FWHM Sensitivity ({[round(c, 1) for c in cwls]} nm) ===", flush=True)
    X_train_full, y_train_full, X_val, y_val, X_test, y_test = load_pixel_cache()
    X_sub, y_sub = stratified_subsample(X_train_full, y_train_full, SUBSAMPLE_SIZE)
    X_sub_f, X_val_f, X_test_f = X_sub.astype(np.float32), X_val.astype(np.float32), X_test.astype(np.float32)

    wls = bands_df["center_nm"].to_numpy(dtype=np.float64)
    nat_all = bands_df["fwhm_nm"].to_numpy(dtype=np.float64)
    vnir_mask = (bands_df["detector"] == "VNIR").to_numpy()
    dlam = np.zeros(len(wls), dtype=np.float64)
    dlam[vnir_mask] = compute_trapezoidal_dlambda(wls[vnir_mask])

    for target_fwhm in TARGET_FWHMS:
        label = f"Native (~{mean_nat:.1f} nm)" if target_fwhm is None else f"{target_fwhm} nm"
        fwhm_num = mean_nat if target_fwhm is None else float(target_fwhm)
        W, fmeta = build_filter_matrix(wls, nat_all, dlam, sel_idx, target_fwhm, vnir_mask=vnir_mask)
        state["filter_details"][label] = fmeta

        print(f"\n=== FWHM: {label} (bands/filter: {[m['n_contributing_bands'] for m in fmeta]}) ===", flush=True)
        X_tr_sim, X_va_sim, X_te_sim = X_sub_f @ W, X_val_f @ W, X_test_f @ W

        for mname, factory in [("LightGBM (300k)", make_lgbm), ("Random Forest (300k)", make_rf)]:
            t1 = time.time()
            m = factory()
            m.fit(X_tr_sim, y_sub)
            res = evaluate_model(m, X_va_sim, y_val, X_te_sim, y_test)
            dt = round(time.time() - t1, 2)
            print(f"  {mname:<20}: Test F1={res['test_macro_f1']:.4f}, Test OA={res['test_oa']:.4f} ({dt}s)", flush=True)
            state["runs"][f"{label}__{mname}"] = {
                "fwhm_label": label, "fwhm_nm": fwhm_num, "model": mname, "train_eval_sec": dt, **res,
            }
            save_state(state)

    print(f"\nDone ({(time.time()-t0)/60:.1f} min). Run 'python src\\plot_results.py' to update figures.", flush=True)


if __name__ == "__main__":
    main()
