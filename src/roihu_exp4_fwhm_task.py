"""Single SLURM array task for Experiment 4 (RQ4) FWHM Simulation on Roihu (100% 3.63M x 5 seeds).

Reuses the exact compute_trapezoidal_dlambda and build_filter_matrix (with hard
wavelengths <= 1000.0 nm Si-CMOS cutoff) from exp4_fwhm_simulation.py, projecting
spectra in float32 chunks of 250,000 rows to keep peak RAM low on 3.63M x 202.

Usage:
  python src/roihu_exp4_fwhm_task.py \
      --band-indices "55,61,88" --fwhm 40 --model lgbm --seed 42 \
      --n-jobs 16 --train-size 0 \
      --output-json results/roihu/exp4/fwhm40_lgbm_seed42.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from exp4_fwhm_simulation import build_filter_matrix, compute_trapezoidal_dlambda
from roihu_utils import (
    RANDOM_SEED,
    evaluate_model,
    get_n_jobs,
    load_metadata,
    load_params_override,
    load_pixel_cache,
    make_lgbm,
    make_rf,
    parse_band_indices,
    save_json_atomic,
    stratified_subsample,
)


PROJECTION_CHUNK_SIZE = 250_000


def project_in_chunks(X: np.ndarray, W: np.ndarray, chunk_size: int = PROJECTION_CHUNK_SIZE) -> np.ndarray:
    """Compute X @ W in float32 chunks to avoid materializing a full float32 copy of X."""
    n_rows = X.shape[0]
    W_f32 = W.astype(np.float32, copy=False)
    out = np.empty((n_rows, W_f32.shape[1]), dtype=np.float32)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        out[start:end] = X[start:end].astype(np.float32, copy=False) @ W_f32
    return out


def parse_fwhm_arg(raw: str) -> float | None:
    cleaned = raw.strip().lower()
    if cleaned == "native":
        return None
    val = float(cleaned)
    if val <= 0:
        raise ValueError(f"--fwhm must be 'native' or a positive number, got {raw!r}")
    return val


def main() -> None:
    parser = argparse.ArgumentParser(description="Roihu SLURM array task for Exp 4 (RQ4) FWHM simulation.")
    parser.add_argument("--band-indices", type=str, required=True, help='Comma-separated band indices, e.g. "55,61,88".')
    parser.add_argument("--fwhm", type=str, required=True, help='"native" or target FWHM in nm (e.g. 20, 25, 40, ..., 100).')
    parser.add_argument("--model", choices=["lgbm", "rf"], required=True)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU cores (defaults to SLURM_CPUS_PER_TASK).")
    parser.add_argument("--train-size", type=int, default=0, help="Training pixels (0 = 100%% of 3.63M).")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--params-json", type=Path, default=None, help="Optional tuned hyperparameter JSON.")
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    sel_idx = parse_band_indices(args.band_indices)
    target_fwhm = parse_fwhm_arg(args.fwhm)
    params_override = load_params_override(args.params_json, args.model)

    bands_df, classes_meta = load_metadata()
    wls = bands_df["center_nm"].to_numpy(dtype=np.float64)
    nat_all = bands_df["fwhm_nm"].to_numpy(dtype=np.float64)
    vnir_mask = (bands_df["detector"] == "VNIR").to_numpy()
    dlam = np.zeros(len(wls), dtype=np.float64)
    dlam[vnir_mask] = compute_trapezoidal_dlambda(wls[vnir_mask])

    cwls = [float(wls[b]) for b in sel_idx]
    nat_fwhms = [float(nat_all[b]) for b in sel_idx]
    mean_nat = round(float(np.mean(nat_fwhms)), 2)
    fwhm_label = (
        f"Native (~{mean_nat:.1f} nm)"
        if target_fwhm is None
        else (f"{int(target_fwhm)} nm" if target_fwhm.is_integer() else f"{target_fwhm} nm")
    )
    fwhm_num = mean_nat if target_fwhm is None else float(target_fwhm)

    W, filter_meta = build_filter_matrix(wls, nat_all, dlam, sel_idx, target_fwhm, vnir_mask=vnir_mask)

    print(
        f"[Roihu Exp4 FWHM] fwhm={fwhm_label} cols={sel_idx} ({[round(c, 1) for c in cwls]} nm) "
        f"bands/filter={[m['n_contributing_bands'] for m in filter_meta]} "
        f"model={args.model} seed={args.seed} train_size={args.train_size} n_jobs={n_jobs}",
        flush=True,
    )

    X_train_full, y_train_full, X_val, y_val, X_test, y_test = load_pixel_cache()
    if args.train_size <= 0 or args.train_size >= len(y_train_full):
        X_tr_sim = project_in_chunks(X_train_full, W)
        y_tr = y_train_full
    else:
        X_sub, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=args.seed)
        X_tr_sim = project_in_chunks(X_sub, W)
        del X_sub
    X_val_sim = project_in_chunks(X_val, W)
    X_test_sim = project_in_chunks(X_test, W)
    del X_train_full, X_val, X_test

    t0 = time.time()
    if args.model == "lgbm":
        model = make_lgbm(seed=args.seed, n_jobs=n_jobs, params_override=params_override)
    else:
        model = make_rf(seed=args.seed, verbose=0, n_jobs=n_jobs, params_override=params_override)

    model.fit(X_tr_sim, y_tr)
    metrics = evaluate_model(model, X_val_sim, y_val, X_test_sim, y_test)
    elapsed = round(time.time() - t0, 2)

    payload = {
        "experiment": "exp4_fwhm",
        "fwhm_arg": args.fwhm,
        "fwhm_label": fwhm_label,
        "fwhm_nm": fwhm_num,
        "model": args.model,
        "seed": args.seed,
        "train_size": int(len(y_tr)),
        "requested_train_size": int(args.train_size),
        "val_size": int(len(y_val)),
        "test_size": int(len(y_test)),
        "n_jobs": int(n_jobs),
        "selected_band_indices": sel_idx,
        "center_wavelengths_nm": cwls,
        "native_fwhms_nm": nat_fwhms,
        "mean_native_fwhm_nm": mean_nat,
        "si_cmos_cutoff_nm": 1000.0,
        "filter_details": filter_meta,
        "params_json": str(args.params_json) if args.params_json is not None else None,
        "params_override": params_override,
        "class_names": [c["name"] for c in classes_meta],
        "train_eval_sec": elapsed,
        **metrics,
    }

    save_json_atomic(payload, args.output_json)
    print(
        f"[Roihu Exp4 Done] {fwhm_label} | {args.model} seed={args.seed} | "
        f"Val F1={metrics['val_macro_f1']:.4f} | Test F1={metrics['test_macro_f1']:.4f} | "
        f"Test OA={metrics['test_oa']*100:.2f}% | {elapsed}s -> {args.output_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
