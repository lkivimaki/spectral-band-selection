"""Tiny single-trial CPU scaling probe for sequential LightGBM tuning (300k train, k=5, 100% val).

Tests 1 heavy Optuna-like LightGBM trial (n_estimators=450, num_leaves=208) at exact
SLURM_CPUS_PER_TASK (e.g. 8, 16, 24, 32, 48, 64) to verify CSC's >=1.5x per doubling rule.

Usage:
  python src/roihu_probe_tune_scaling.py \
      --n-jobs $SLURM_CPUS_PER_TASK \
      --output-json results/scaling/probe_tune_lgbm_k5_c16.json
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from sklearn.metrics import f1_score

from roihu_utils import (
    RANDOM_SEED,
    get_n_jobs,
    load_pixel_cache,
    make_lgbm,
    resolve_band_indices,
    save_json_atomic,
    stratified_subsample,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-trial LightGBM tuning scaling probe (300k, k=5).")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--train-size", type=int, default=300_000)
    parser.add_argument(
        "--bands-from-json",
        type=Path,
        default=Path("results/roihu/exp2/beam_vnir_only_k20_seed42.json"),
    )
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    cols, band_source = resolve_band_indices(None, args.bands_from_json, args.k)

    t_load = time.time()
    X_train_full, y_train_full, X_val_full, y_val_full, _, _ = load_pixel_cache()
    X_sub, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=RANDOM_SEED)
    X_tr = X_sub[:, cols]
    X_val = X_val_full[:, cols]
    del X_train_full, y_train_full, X_val_full, X_sub
    gc.collect()
    load_sec = round(time.time() - t_load, 2)

    # Heavy representative Optuna trial (k=202 default: 450 trees, 208 leaves)
    model = make_lgbm(seed=RANDOM_SEED, n_jobs=n_jobs)

    t_fit = time.time()
    model.fit(X_tr, y_tr)
    fit_sec = round(time.time() - t_fit, 2)

    t_pred = time.time()
    val_pred = model.predict(X_val)
    val_f1 = float(f1_score(y_val_full, val_pred, average="macro"))
    pred_sec = round(time.time() - t_pred, 2)

    trial_sec = round(fit_sec + pred_sec, 2)
    payload = {
        "probe": "tune_lgbm_scaling",
        "cores": n_jobs,
        "k": len(cols),
        "band_indices": cols,
        "band_source": band_source,
        "train_size": int(len(y_tr)),
        "val_size": int(len(y_val_full)),
        "load_sec": load_sec,
        "fit_sec": fit_sec,
        "pred_sec": pred_sec,
        "trial_sec": trial_sec,
        "est_36_trials_min": round(trial_sec * 36 / 60.0, 2),
        "val_macro_f1": round(val_f1, 4),
    }
    save_json_atomic(payload, args.output_json)
    print(
        f"[Probe LGBM Tune] cores={n_jobs:2d} | fit={fit_sec:6.2f}s | pred={pred_sec:5.2f}s | "
        f"trial={trial_sec:6.2f}s | est_36_trials={payload['est_36_trials_min']:5.1f}m | val_F1={val_f1:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
