"""Dedicated Optuna TPE Hyperparameter Tuning for the Exp 2.3 Intersection (k in {3, 5, 10, 20}).

Mirrors roihu_tune_k3.py (Trial 0 = k=202 default baseline + 35 TPE trials = 36 total,
300k stratified train, scored strictly on 100% of validation set = 516,652 px, zero test
leakage) while scaling feature-subsampling choices deterministically with k:
  - RF max_features:
      k == 3 -> [1, 2, 3] (exact parity with roihu_tune_k3.py)
      k >  3 -> sorted({1, int(sqrt(k)), int(0.5*k), int(0.75*k), k})
  - LGBM colsample_bytree:
      k == 3 -> categorical [0.67, 1.0] (exact parity with roihu_tune_k3.py)
      k >  3 -> float in [0.5, 1.0] (Trial 0 uses k=202 default 0.771)

Supports either explicit --band-indices or --bands-from-json + --k (reads Exp 1 ranking
JSONs, LGBM beam JSONs, or RF beam JSONs directly).

Usage:
  python src/roihu_tune_intersection.py \
      --bands-from-json results/roihu/exp2/beam_vnir_only_k20_seed42.json --k 10 \
      --arm beam_vnir_only --model lgbm --n-trials 35 --train-size 300000 \
      --seed 42 --n-jobs 16 \
      --output-json results/roihu/tune_intersection/lgbm_beam_vnir_only_k10_tuned.json
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path

import optuna
from sklearn.metrics import accuracy_score, f1_score

from roihu_utils import (
    LGBM_K202_DEFAULTS,
    RANDOM_SEED,
    RF_K202_DEFAULTS,
    get_n_jobs,
    load_metadata,
    load_pixel_cache,
    make_lgbm,
    make_rf,
    resolve_band_indices,
    save_json_atomic,
    stratified_subsample,
)


optuna.logging.set_verbosity(optuna.logging.WARNING)


def rf_max_features_choices(n_features: int) -> list[int]:
    """Deterministic integer max_features grid scaled to k (exact k=3 parity)."""
    if n_features == 3:
        return [1, 2, 3]
    candidates = {
        1,
        max(1, int(math.sqrt(n_features))),
        max(1, int(0.5 * n_features)),
        max(1, int(0.75 * n_features)),
        n_features,
    }
    return sorted(c for c in candidates if 1 <= c <= n_features)


def build_trial0_params(model_key: str, n_features: int) -> tuple[dict, str, dict]:
    """Map current k=202 defaults from utils.py into the k-scaled Optuna search space."""
    if model_key == "lgbm":
        if n_features == 3:
            trial0 = {**LGBM_K202_DEFAULTS, "colsample_bytree": 0.67}
            space_meta = {"colsample_bytree": [0.67, 1.0]}
            note = "Mirrors k=202 Trial 25 defaults (k=3 parity: colsample_bytree 0.771 -> 0.67)."
        else:
            trial0 = dict(LGBM_K202_DEFAULTS)
            space_meta = {"colsample_bytree_range": [0.5, 1.0]}
            note = f"Mirrors k=202 Trial 25 defaults directly (k={n_features}, colsample_bytree=0.771)."
        return trial0, note, space_meta

    mf_choices = rf_max_features_choices(n_features)
    eq_mf = max(1, min(n_features, int(float(RF_K202_DEFAULTS["max_features"]) * n_features)))
    if eq_mf not in mf_choices:
        mf_choices = sorted(set(mf_choices) | {eq_mf})
    trial0 = {**RF_K202_DEFAULTS, "max_features": eq_mf}
    space_meta = {"max_features_choices": mf_choices}
    note = f"Mirrors k=202 Trial 14 defaults (max_features 0.5 on k={n_features} -> int {eq_mf})."
    return trial0, note, space_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna TPE tuning for Exp 2.3 intersection (k=3,5,10,20).")
    parser.add_argument("--band-indices", type=str, default=None, help='Comma-separated band indices, e.g. "55,61,88".')
    parser.add_argument("--bands-from-json", type=Path, default=None, help="Exp1 ranking or Exp2 beam JSON file.")
    parser.add_argument("--k", type=int, default=None, help="Band count k when using --bands-from-json.")
    parser.add_argument("--arm", type=str, default="custom", help="Arm label (e.g. importance, beam_vnir_only, beam_vnir_swir).")
    parser.add_argument("--model", choices=["lgbm", "rf"], required=True)
    parser.add_argument("--n-trials", type=int, default=35, help="Number of TPE trials (plus Trial 0 baseline).")
    parser.add_argument("--train-size", type=int, default=300_000, help="Stratified train pixels (0 = full 3.63M).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU cores (defaults to SLURM_CPUS_PER_TASK).")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    cols, band_source = resolve_band_indices(args.band_indices, args.bands_from_json, args.k)
    n_features = len(cols)
    bands_df, _ = load_metadata()
    wls = [float(bands_df.loc[b, "center_nm"]) for b in cols]

    X_train_full, y_train_full, X_val_full, y_val_full, _, _ = load_pixel_cache()
    if args.train_size <= 0 or args.train_size >= len(y_train_full):
        X_tr = X_train_full[:, cols]
        y_tr = y_train_full
    else:
        X_sub, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=args.seed)
        X_tr = X_sub[:, cols]
        del X_sub
    X_val = X_val_full[:, cols]
    del X_train_full, X_val_full
    gc.collect()

    trial0_params, trial0_note, space_meta = build_trial0_params(args.model, n_features)
    total_trials = args.n_trials + 1
    rf_mf_choices = space_meta.get("max_features_choices")

    print(
        f"[Roihu Tune Intersection] arm={args.arm} model={args.model} k={n_features} "
        f"source={band_source} cols={cols} train={len(y_tr):,} val={len(y_val_full):,} "
        f"trials={total_trials} (Trial 0 + {args.n_trials} TPE) seed={args.seed} n_jobs={n_jobs}",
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
            "experiment": "tune_intersection",
            "arm": args.arm,
            "model": args.model,
            "k": n_features,
            "band_source": band_source,
            "band_indices": cols,
            "center_wavelengths_nm": wls,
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
        f"[Roihu Tune Intersection Done] arm={args.arm} model={args.model} k={n_features} | "
        f"Trial 0={trials_log[0]['val_macro_f1']:.4f} -> Best (Trial {best['trial']})={best['val_macro_f1']:.4f} | "
        f"params={best['params']} -> {args.output_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
