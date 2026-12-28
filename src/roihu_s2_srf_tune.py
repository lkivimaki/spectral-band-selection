"""Dedicated Optuna TPE Hyperparameter Tuning for ESA Sentinel-2A SRF Baselines on Roihu.

Supports both k=3 baselines (s2_srf_rgb, s2_srf_cir, s2_srf_re) and multi-band intact
baselines (s2_srf_vnir8, s2_srf_land9, s2_srf_all11). Uses the exact same k-scaled
equal-budget Optuna protocol as roihu_tune_k3.py (at k=3) and roihu_tune_intersection.py
(at k > 3): Trial 0 = k=202 default + 35 TPE trials = 36 total, 300k stratified train,
100% official val Macro F1, seed=42, zero test-set leakage.

Usage:
  python src/roihu_s2_srf_tune.py \
      --s2-preset s2_srf_land9 --model lgbm --n-trials 35 \
      --train-size 300000 --seed 42 --n-jobs 24 \
      --output-json results/roihu/tune_s2_srf_multi/lgbm_s2_srf_land9_tuned.json
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import optuna
from sklearn.metrics import accuracy_score, f1_score

from roihu_tune_intersection import build_trial0_params
from roihu_utils import (
    RANDOM_SEED,
    get_n_jobs,
    load_metadata,
    load_pixel_cache,
    make_lgbm,
    make_rf,
    save_json_atomic,
    stratified_subsample,
)
from s2_srf import (
    SRF_SOURCE_DOC,
    build_s2_srf_matrix,
    project_in_chunks,
    resolve_s2_bands,
)


optuna.logging.set_verbosity(optuna.logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dedicated Optuna TPE tuning for ESA Sentinel-2A SRF baselines (zero test leakage)."
    )
    parser.add_argument(
        "--s2-preset",
        type=str,
        default=None,
        help="Preset: s2_srf_rgb, s2_srf_cir, s2_srf_re, s2_srf_vnir8, s2_srf_land9, or s2_srf_all11.",
    )
    parser.add_argument("--s2-bands", type=str, default=None, help='Comma-separated S2 bands, e.g. "B2,B3,B4".')
    parser.add_argument("--model", choices=["lgbm", "rf"], required=True)
    parser.add_argument("--n-trials", type=int, default=35, help="Number of TPE trials (plus Trial 0 baseline).")
    parser.add_argument("--train-size", type=int, default=300_000, help="Stratified train pixels (0 = full 3.63M).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU cores (defaults to SLURM_CPUS_PER_TASK).")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    s2_bands, preset_key = resolve_s2_bands(args.s2_preset, args.s2_bands)
    n_features = len(s2_bands)
    bands_df, _ = load_metadata()
    W, srf_meta = build_s2_srf_matrix(bands_df, s2_bands)
    cwls = [float(m["esa_cwl_nm"]) for m in srf_meta]
    fwhms = [float(m["esa_fwhm_nm"]) for m in srf_meta]

    X_train_full, y_train_full, X_val_full, y_val_full, _, _ = load_pixel_cache()
    if args.train_size <= 0 or args.train_size >= len(y_train_full):
        X_tr = project_in_chunks(X_train_full, W)
        y_tr = y_train_full
    else:
        X_sub, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=args.seed)
        X_tr = project_in_chunks(X_sub, W)
        del X_sub
    X_val = project_in_chunks(X_val_full, W)
    del X_train_full, X_val_full
    gc.collect()

    trial0_params, trial0_note, space_meta = build_trial0_params(args.model, n_features)
    total_trials = args.n_trials + 1
    rf_mf_choices = space_meta.get("max_features_choices")

    print(
        f"[Roihu Tune S2-SRF] preset={preset_key} k={n_features} bands={s2_bands} "
        f"({[round(w, 1) for w in cwls]} nm, FWHM={[round(f, 1) for f in fwhms]} nm) "
        f"model={args.model} train={len(y_tr):,} val={len(y_val_full):,} "
        f"trials={total_trials} (Trial 0 + {args.n_trials} TPE) space={space_meta} "
        f"seed={args.seed} n_jobs={n_jobs}",
        flush=True,
    )

    trials_log: list[dict] = []
    best = {"val_macro_f1": -1.0, "val_oa": -1.0, "trial": -1, "params": None}
    t_all = time.time()

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(trial0_params)

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        if args.model == "lgbm":
            if n_features == 3:
                colsample = trial.suggest_categorical("colsample_bytree", [0.67, 1.0])
            else:
                colsample = round(trial.suggest_float("colsample_bytree", 0.5, 1.0), 3)
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 650, step=50),
                "learning_rate": round(trial.suggest_float("learning_rate", 0.02, 0.15, log=True), 4),
                "num_leaves": trial.suggest_int("num_leaves", 31, 300),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
                "colsample_bytree": colsample,
                "subsample": round(trial.suggest_float("subsample", 0.7, 1.0), 3),
            }
            model = make_lgbm(seed=args.seed, n_jobs=n_jobs, params_override=params)
        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 350, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [15, 20, 25, 35, None]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
                "max_features": trial.suggest_categorical("max_features", rf_mf_choices),
            }
            model = make_rf(seed=args.seed, verbose=0, n_jobs=n_jobs, params_override=params)

        model.fit(X_tr, y_tr)
        val_pred = model.predict(X_val)
        val_f1 = float(f1_score(y_val_full, val_pred, average="macro"))
        val_oa = float(accuracy_score(y_val_full, val_pred))
        dt = round(time.time() - t0, 2)

        idx = trial.number
        tag = " [K202_DEFAULT]" if idx == 0 else ""
        star = ""
        if val_f1 > best["val_macro_f1"]:
            best["val_macro_f1"] = val_f1
            best["val_oa"] = val_oa
            best["trial"] = idx
            best["params"] = params
            star = " <-- NEW BEST"

        print(
            f"  Trial {idx:02d}{tag}: val_F1={val_f1:.4f} | val_OA={val_oa*100:.2f}% | "
            f"{dt}s | {params}{star}",
            flush=True,
        )

        trials_log.append({
            "trial": idx,
            "is_default": idx == 0,
            "params": params,
            "val_macro_f1": val_f1,
            "val_oa": val_oa,
            "fit_eval_sec": dt,
        })

        payload = {
            "experiment": "tune_k3_s2_srf" if n_features == 3 else "tune_s2_srf_multi",
            "model": args.model,
            "k": n_features,
            "s2_preset": preset_key,
            "s2_bands": s2_bands,
            "center_wavelengths_nm": cwls,
            "esa_fwhm_nm": fwhms,
            "srf_source": SRF_SOURCE_DOC,
            "srf_details": srf_meta,
            "search_space_k_scaled": space_meta,
            "train_size": int(len(y_tr)),
            "requested_train_size": int(args.train_size),
            "val_size": int(len(y_val_full)),
            "seed": args.seed,
            "n_jobs": n_jobs,
            "n_trials_requested": args.n_trials,
            "total_trials_planned": total_trials,
            "trial0_note": trial0_note,
            "trial0_val_macro_f1": trials_log[0]["val_macro_f1"],
            "best_trial": best["trial"],
            "best_val_macro_f1": best["val_macro_f1"],
            "best_val_oa": best["val_oa"],
            "best_params": best["params"],
            "elapsed_sec": round(time.time() - t_all, 2),
            "trials": trials_log,
        }
        save_json_atomic(payload, args.output_json)
        return val_f1

    study.optimize(objective, n_trials=total_trials)
    print(
        f"[Roihu Tune S2-SRF Done] preset={preset_key} k={n_features} model={args.model} | "
        f"Trial 0={trials_log[0]['val_macro_f1']:.4f} -> "
        f"Best (Trial {best['trial']})={best['val_macro_f1']:.4f} | params={best['params']} -> {args.output_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
