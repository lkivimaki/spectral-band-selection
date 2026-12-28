"""Ultra-short full-3.63M scaling probe for upcoming Exp 2.3 eval_intersection jobs.

Runs 1/5th to 1/6th of the real tuned trees (50 trees for RF, 100 trees for LGBM) on
100% of train (3.63M), val (516k), and test (1.05M) using the exact heaviest tuned k=20
hyperparameters so each core-count probe finishes in ~15-60s and predicts full fit+predict
runtime and RAM for CSC's >=1.5x per doubling rule.

Usage:
  python src/roihu_probe_eval_scaling.py \
      --model rf --n-jobs $SLURM_CPUS_PER_TASK \
      --output-json results/scaling/probe_eval_rf_k20_c64.json
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from roihu_utils import (
    RANDOM_SEED,
    evaluate_model,
    get_n_jobs,
    load_params_override,
    load_pixel_cache,
    make_lgbm,
    make_rf,
    resolve_band_indices,
    save_json_atomic,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ultra-short full-3.63M scaling probe for tuned k=20 eval.")
    parser.add_argument("--model", choices=["lgbm", "rf"], required=True)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--n-estimators-probe", type=int, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    if args.model == "lgbm":
        bands_json = Path("results/roihu/exp2/beam_vnir_only_k20_seed42.json")
        params_json = Path("results/roihu/tune_intersection/lgbm_beam_vnir_only_k20_tuned.json")
        probe_trees = args.n_estimators_probe or 100
    else:
        bands_json = Path("results/roihu/exp2/beam_rf_vnir_swir_k20_seed42.json")
        params_json = Path("results/roihu/tune_intersection/rf_beam_vnir_swir_k20_tuned.json")
        probe_trees = args.n_estimators_probe or 50

    cols, band_source = resolve_band_indices(None, bands_json, 20)
    params = load_params_override(params_json, args.model) or {}
    full_trees = int(params.get("n_estimators", 450 if args.model == "lgbm" else 250))
    scale_factor = full_trees / float(probe_trees)
    probe_params = {**params, "n_estimators": probe_trees}

    t_load = time.time()
    X_tr_full, y_tr, X_va_full, y_va, X_te_full, y_te = load_pixel_cache()
    X_tr = X_tr_full[:, cols]
    X_va = X_va_full[:, cols]
    X_te = X_te_full[:, cols]
    del X_tr_full, X_va_full, X_te_full
    gc.collect()
    load_sec = round(time.time() - t_load, 2)

    if args.model == "lgbm":
        model = make_lgbm(seed=RANDOM_SEED, n_jobs=n_jobs, params_override=probe_params)
    else:
        model = make_rf(seed=RANDOM_SEED, verbose=0, n_jobs=n_jobs, params_override=probe_params)

    t_fit = time.time()
    model.fit(X_tr, y_tr)
    fit_sec = round(time.time() - t_fit, 2)

    t_eval = time.time()
    metrics = evaluate_model(model, X_va, y_va, X_te, y_te)
    eval_sec = round(time.time() - t_eval, 2)

    probe_total = round(fit_sec + eval_sec, 2)
    est_full_sec = round(probe_total * scale_factor, 2)

    payload = {
        "probe": "eval_intersection_k20_scaling",
        "model": args.model,
        "cores": n_jobs,
        "k": 20,
        "band_source": band_source,
        "params_json": str(params_json),
        "probe_trees": probe_trees,
        "full_trees": full_trees,
        "scale_factor": round(scale_factor, 3),
        "load_sec": load_sec,
        "fit_sec": fit_sec,
        "eval_sec": eval_sec,
        "probe_total_sec": probe_total,
        "est_full_eval_min": round(est_full_sec / 60.0, 2),
        "val_macro_f1_probe": round(metrics["val_macro_f1"], 4),
    }
    save_json_atomic(payload, args.output_json)
    print(
        f"[Probe Eval {args.model.upper()}] cores={n_jobs:3d} | fit={fit_sec:6.2f}s | eval={eval_sec:6.2f}s | "
        f"total={probe_total:6.2f}s | est_full({full_trees}t)={payload['est_full_eval_min']:5.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
