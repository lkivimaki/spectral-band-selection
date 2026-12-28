r"""Multi-fidelity Hyperparameter Tuning (Stage 0) with Optuna (TPE Bayesian HPO).

Uses Optuna's Tree-structured Parzen Estimator (Akiba et al., 2019) on a
150,000-pixel stratified training subsample (202 bands), scoring every trial
strictly on 100% of the official validation set (516,652 px) using Macro F1
(zero test-set leakage). Trial 0 is enqueued with the original baseline
defaults for direct comparison.

Install once inside activated .venv:
  pip install optuna

Usage (inside activated .venv):
  python src\tune_hyperparameters.py
  python src\tune_hyperparameters.py --n-trials 25
  python src\tune_hyperparameters.py --model lgbm --n-trials 25
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from utils import (
    RANDOM_SEED,
    RESULTS_DIR,
    load_pixel_cache,
    stratified_subsample,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

JSON_PATH = RESULTS_DIR / "hyperparameter_tuning.json"
CSV_PATH = RESULTS_DIR / "hyperparameter_tuning.csv"
TUNE_SUBSAMPLE = 150_000


LGBM_DEFAULT = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 20,
    "colsample_bytree": 1.0,
    "subsample": 1.0,
}

RF_DEFAULT = {
    "n_estimators": 200,
    "max_depth": 25,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
}


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    rows = []
    for model_name, trials in state["trials"].items():
        for t in trials:
            rows.append({
                "model": model_name,
                "trial": t["trial"],
                "val_macro_f1": t["val_macro_f1"],
                "val_oa": t["val_oa"],
                "fit_eval_sec": t["fit_eval_sec"],
                "params": json.dumps(t["params"]),
            })
    if rows:
        pd.DataFrame(rows).sort_values(["model", "val_macro_f1"], ascending=[True, False]).to_csv(
            CSV_PATH, index=False
        )


def run_optuna_search(
    model_name: str,
    default_params: dict,
    n_trials: int,
    X_tr,
    y_tr,
    X_val,
    y_val,
    state: dict,
) -> None:
    trials_log: list[dict] = []
    best = {"val_macro_f1": -1.0, "params": None}

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(default_params)

    total_trials = n_trials + 1  # Trial 0 (default) + n_trials TPE trials
    print(f"\n=== Optuna TPE Tuning: {model_name} ({total_trials} trials on {len(X_tr):,} train px, 202 bands) ===")

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        if model_name == "LightGBM":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=50),
                "learning_rate": round(trial.suggest_float("learning_rate", 0.02, 0.15, log=True), 4),
                "num_leaves": trial.suggest_int("num_leaves", 31, 255),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
                "colsample_bytree": round(trial.suggest_float("colsample_bytree", 0.5, 1.0), 3),
                "subsample": round(trial.suggest_float("subsample", 0.7, 1.0), 3),
            }
            sub_freq = 1 if params["subsample"] < 1.0 else 0
            model = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=15,
                subsample_for_bin=200_000,
                subsample_freq=sub_freq,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
                **params,
            )
        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 350, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [15, 20, 25, 35, None]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.2, 0.3, 0.5]),
            }
            model = RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                **params,
            )

        model.fit(X_tr, y_tr)
        val_pred = model.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        val_oa = float(accuracy_score(y_val, val_pred))
        dt = round(time.time() - t0, 1)

        i = trial.number
        tag = " [DEFAULT]" if i == 0 else ""
        star = ""
        if val_f1 > best["val_macro_f1"]:
            best["val_macro_f1"] = val_f1
            best["params"] = params
            star = " <-- NEW BEST"

        print(f"  Trial {i:02d}{tag}: val_F1={val_f1:.4f} | val_OA={val_oa*100:.2f}% | {dt}s | {params}{star}")
        trials_log.append({
            "trial": i,
            "is_default": i == 0,
            "params": params,
            "val_macro_f1": val_f1,
            "val_oa": val_oa,
            "fit_eval_sec": dt,
        })
        state["trials"][model_name] = trials_log
        state["best"][model_name] = {"val_macro_f1": best["val_macro_f1"], "params": best["params"]}
        save_state(state)
        return val_f1

    study.optimize(objective, n_trials=total_trials)
    print(f"Best {model_name}: val_F1={best['val_macro_f1']:.4f} | params={best['params']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna TPE multi-fidelity hyperparameter tuning.")
    parser.add_argument("--model", choices=["lgbm", "rf", "both"], default="both")
    parser.add_argument("--n-trials", type=int, default=25, help="TPE trials per model (plus Trial 0 default).")
    args = parser.parse_args()

    X_train, y_train, X_val, y_val, _, _ = load_pixel_cache()
    X_tr, y_tr = stratified_subsample(X_train, y_train, n_samples=TUNE_SUBSAMPLE, seed=RANDOM_SEED)

    if JSON_PATH.exists():
        state = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    else:
        state = {
            "config": {
                "method": "Optuna TPESampler (Akiba et al., 2019)",
                "random_seed": RANDOM_SEED,
                "tune_subsample": TUNE_SUBSAMPLE,
                "n_bands": 202,
            },
            "trials": {},
            "best": {},
        }

    if args.model in ("lgbm", "both"):
        run_optuna_search("LightGBM", LGBM_DEFAULT, args.n_trials, X_tr, y_tr, X_val, y_val, state)
    if args.model in ("rf", "both"):
        run_optuna_search("Random Forest", RF_DEFAULT, args.n_trials, X_tr, y_tr, X_val, y_val, state)

    print(f"\nSaved tuning results to {JSON_PATH} and {CSV_PATH}")


if __name__ == "__main__":
    main()
