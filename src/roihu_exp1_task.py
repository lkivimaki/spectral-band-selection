"""Single SLURM array task for Experiment 1 (RQ1) on Roihu (up to 100% 3.63M pixels x 5 seeds).

Usage:
  python src/roihu_exp1_task.py \
      --seed 42 --k 202 --model lgbm --n-jobs 16 \
      --output-json results/roihu/exp1/lgbm_k202_seed42.json

  python src/roihu_exp1_task.py \
      --seed 42 --k 20 --model rf --n-jobs 16 \
      --ranking-json results/roihu/exp1/lgbm_k202_seed42.json \
      --output-json results/roihu/exp1/rf_k20_seed42.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from roihu_utils import (
    evaluate_model,
    get_n_jobs,
    load_metadata,
    load_params_override,
    load_pixel_cache,
    make_lgbm,
    make_rf,
    save_json_atomic,
    stratified_subsample,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Roihu SLURM array task for Experiment 1 (RQ1).")
    parser.add_argument("--seed", type=int, required=True, help="Random seed for training/subsampling.")
    parser.add_argument("--k", type=int, required=True, help="Number of top spectral bands (e.g. 202, 100, ..., 3).")
    parser.add_argument("--model", choices=["lgbm", "rf"], required=True, help="Classifier family.")
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU cores (defaults to SLURM_CPUS_PER_TASK).")
    parser.add_argument("--output-json", type=Path, required=True, help="Atomic output JSON path.")
    parser.add_argument(
        "--train-size",
        type=int,
        default=0,
        help="Training pixel count (0 = 100%% of full 3.63M training set).",
    )
    parser.add_argument(
        "--ranking-json",
        type=Path,
        default=None,
        help="JSON containing ranked_band_indices_all_202 (required when k < 202 or model == rf).",
    )
    parser.add_argument(
        "--params-json",
        type=Path,
        default=None,
        help="Optional Optuna tuned-params JSON overriding default k=202 hyperparameters.",
    )
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    params_override = (
        load_params_override(args.params_json, args.model)
        if args.params_json is not None
        else None
    )
    bands_df, classes_meta = load_metadata()
    n_total_bands = len(bands_df)
    if not (1 <= args.k <= n_total_bands):
        raise ValueError(f"--k must be in [1, {n_total_bands}], got {args.k}")

    is_full_k202_run = args.k == n_total_bands

    # Preserve RF max_features subsampling rule when transferring integer k=202 Optuna
    # params to pruned k < 202 runs (otherwise sklearn clamps int > k to 100% bagging).
    if (
        not is_full_k202_run
        and args.model == "rf"
        and params_override is not None
        and isinstance(params_override.get("max_features"), int)
        and not isinstance(params_override.get("max_features"), bool)
        and params_override["max_features"] > 1
    ):
        mf_int = int(params_override["max_features"])
        if mf_int == int(math.sqrt(n_total_bands)):
            params_override["max_features"] = "sqrt"
        else:
            params_override["max_features"] = round(mf_int / float(n_total_bands), 6)

    if not is_full_k202_run:
        if args.ranking_json is not None:
            ranking_payload = json.loads(args.ranking_json.read_text(encoding="utf-8"))
            ranked = [int(b) for b in ranking_payload["ranked_band_indices_all_202"]]
            sel = ranked[: args.k]
        else:
            raise ValueError("--ranking-json is required when --k < 202.")
    else:
        sel = list(range(n_total_bands))

    print(
        f"[Roihu Exp1] model={args.model} k={args.k} seed={args.seed} "
        f"train_size={args.train_size} n_jobs={n_jobs}",
        flush=True,
    )

    X_train_full, y_train_full, X_val, y_val, X_test, y_test = load_pixel_cache()
    if args.train_size <= 0 or args.train_size >= len(y_train_full):
        X_tr, y_tr = X_train_full, y_train_full
    else:
        X_tr, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=args.seed)
        del X_train_full, y_train_full

    if is_full_k202_run:
        X_tr_sel, X_val_sel, X_test_sel = X_tr, X_val, X_test
    else:
        X_tr_sel = X_tr[:, sel]
        X_val_sel = X_val[:, sel]
        X_test_sel = X_test[:, sel]
        del X_tr, X_val, X_test
        if "X_train_full" in locals():
            del X_train_full
        gc.collect()

    t0 = time.time()
    if args.model == "lgbm":
        model = make_lgbm(seed=args.seed, n_jobs=n_jobs, params_override=params_override)
        model.fit(
            X_tr_sel,
            y_tr,
            eval_set=[(X_val_sel[:10_000], y_val[:10_000])],
            callbacks=[lgb.log_evaluation(period=50)],
        )
    else:
        model = make_rf(seed=args.seed, verbose=0, n_jobs=n_jobs, params_override=params_override)
        model.fit(X_tr_sel, y_tr)

    metrics = evaluate_model(model, X_val_sel, y_val, X_test_sel, y_test)
    elapsed = round(time.time() - t0, 2)

    payload: dict = {
        "experiment": "exp1",
        "model": args.model,
        "k": args.k,
        "seed": args.seed,
        "train_size": int(len(y_tr)),
        "requested_train_size": int(args.train_size),
        "val_size": int(len(y_val)),
        "test_size": int(len(y_test)),
        "n_jobs": int(n_jobs),
        "ranking_json": str(args.ranking_json) if args.ranking_json is not None else None,
        "params_json": str(args.params_json) if args.params_json is not None else None,
        "params_override": params_override,
        "selected_bands": [int(b) for b in sel],
        "class_names": [c["name"] for c in classes_meta],
        "train_eval_sec": elapsed,
        **metrics,
    }

    if is_full_k202_run and args.model == "lgbm":
        gain = model.booster_.feature_importance(importance_type="gain")
        ranked = np.argsort(gain)[::-1].tolist()
        payload["ranking_source"] = "lgbm_gain"
        payload["ranked_band_indices_all_202"] = [int(b) for b in ranked]
        payload["gain_importance_all_202"] = [float(v) for v in gain]
        payload["top20_bands_by_lgbm_gain"] = [
            {
                "rank": r + 1,
                "band_idx": int(b),
                "center_nm": float(bands_df.loc[b, "center_nm"]),
                "fwhm_nm": float(bands_df.loc[b, "fwhm_nm"]),
                "gain_importance": float(gain[b]),
            }
            for r, b in enumerate(ranked[:20])
        ]
    elif is_full_k202_run and args.model == "rf":
        mdi = model.feature_importances_
        ranked = np.argsort(mdi)[::-1].tolist()
        payload["ranking_source"] = "rf_mdi"
        payload["ranked_band_indices_all_202"] = [int(b) for b in ranked]
        payload["mdi_importance_all_202"] = [float(v) for v in mdi]
        payload["top20_bands_by_rf_mdi"] = [
            {
                "rank": r + 1,
                "band_idx": int(b),
                "center_nm": float(bands_df.loc[b, "center_nm"]),
                "fwhm_nm": float(bands_df.loc[b, "fwhm_nm"]),
                "mdi_importance": float(mdi[b]),
            }
            for r, b in enumerate(ranked[:20])
        ]

    save_json_atomic(payload, args.output_json)
    print(
        f"[Roihu Exp1 Done] model={args.model} k={args.k} seed={args.seed} | "
        f"Val F1={metrics['val_macro_f1']:.4f} | Test F1={metrics['test_macro_f1']:.4f} | "
        f"Test OA={metrics['test_oa']*100:.2f}% | {elapsed}s -> {args.output_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
