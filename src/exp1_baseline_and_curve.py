r"""Experiment 1 (RQ1): 202-band baseline & band-count reduction curve.

Steps:
  1. Train full-data LightGBM (3.63M px, k=202) -> upper-bound baseline & 202-band gain ranking.
  2. Draw reproducible 300k stratified training subsample (seed=42).
  3. Train LightGBM & Random Forest across k in [202, 100, 50, 20, 10, 5, 3] top bands.
  4. Evaluate every model on 100% of val (516k) and test (1.05M) and save to results/.

Usage (inside activated .venv):
  python src\exp1_baseline_and_curve.py              # run all steps
  python src\exp1_baseline_and_curve.py --only-full  # full-data baseline only
  python src\exp1_baseline_and_curve.py --model lgbm # 300k LightGBM sweep only
  python src\exp1_baseline_and_curve.py --model rf   # 300k Random Forest sweep only
  python src\plot_results.py                         # regenerate all figures
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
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


JSON_PATH = RESULTS_DIR / "exp1_band_reduction.json"
CSV_PATH = RESULTS_DIR / "exp1_band_reduction.csv"
K_LIST = [202, 100, 50, 20, 10, 5, 3]


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    rows = [
        {k: run[k] for k in ("k", "model", "val_macro_f1", "val_oa", "test_macro_f1", "test_oa", "train_eval_sec")}
        for run in state["runs"].values()
    ]
    if rows:
        pd.DataFrame(rows).sort_values(["model", "k"], ascending=[True, False]).to_csv(CSV_PATH, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1 (RQ1): 202-band baseline & reduction curve.")
    parser.add_argument("--only-full", action="store_true", help="Run only the full-3.63M LightGBM k=202 baseline.")
    parser.add_argument("--model", choices=["lgbm", "rf", "both"], default=None, help="Run only chosen 300k sweep model(s).")
    args = parser.parse_args()

    bands_df, classes_meta = load_metadata()
    state = (
        json.loads(JSON_PATH.read_text(encoding="utf-8"))
        if JSON_PATH.exists()
        else {
            "config": {
                "random_seed": RANDOM_SEED,
                "subsample_size": SUBSAMPLE_SIZE,
                "k_list": K_LIST,
                "class_names": [c["name"] for c in classes_meta],
            },
            "full_data_lgbm_202": None,
            "ranked_band_indices_all_202": None,
            "top20_bands_by_lgbm_gain": None,
            "runs": {},
        }
    )

    run_full = args.only_full or (args.model is None)
    run_lgbm = (args.model in ("lgbm", "both")) or (not args.only_full and args.model is None)
    run_rf = (args.model in ("rf", "both")) or (not args.only_full and args.model is None)

    t0 = time.time()
    print("=== Experiment 1 (RQ1): 202-Band Baseline & Band-Count Reduction ===", flush=True)
    X_train_full, y_train_full, X_val, y_val, X_test, y_test = load_pixel_cache()

    # Step 1: Full-data LightGBM (k=202) -> baseline & 202-band split-gain importance ranking
    if run_full:
        print("\n[Step 1] Full-data LightGBM (3.63M px, 202 bands)...", flush=True)
        t1 = time.time()
        model = make_lgbm()
        model.fit(
            X_train_full,
            y_train_full,
            eval_set=[(X_val[:10_000], y_val[:10_000])],
            callbacks=[lgb.log_evaluation(period=50)],
        )
        metrics = evaluate_model(model, X_val, y_val, X_test, y_test)
        gain = model.booster_.feature_importance(importance_type="gain")
        ranked = np.argsort(gain)[::-1].tolist()

        state["full_data_lgbm_202"] = {"train_pixels": len(y_train_full), "train_eval_sec": round(time.time() - t1, 2), **metrics}
        state["ranked_band_indices_all_202"] = ranked
        state["top20_bands_by_lgbm_gain"] = [
            {
                "rank": r + 1,
                "band_idx": int(b),
                "center_nm": float(bands_df.loc[b, "center_nm"]),
                "fwhm_nm": float(bands_df.loc[b, "fwhm_nm"]),
                "gain_importance": float(gain[b]),
            }
            for r, b in enumerate(ranked[:20])
        ]
        save_state(state)
        print(f"  Test Macro F1={metrics['test_macro_f1']:.4f}, Test OA={metrics['test_oa']:.4f}", flush=True)

    if not (run_lgbm or run_rf):
        return

    ranked = state["ranked_band_indices_all_202"]
    X_sub, y_sub = stratified_subsample(X_train_full, y_train_full, SUBSAMPLE_SIZE)

    # Step 2: Band-count reduction sweep (202 -> 3)
    for k in K_LIST:
        sel = ranked[:k]
        if run_lgbm:
            t1 = time.time()
            m = make_lgbm()
            m.fit(X_sub[:, sel], y_sub, eval_set=[(X_val[:10_000, sel], y_val[:10_000])], callbacks=[lgb.log_evaluation(period=50)])
            res = evaluate_model(m, X_val[:, sel], y_val, X_test[:, sel], y_test)
            dt = round(time.time() - t1, 2)
            print(f"  k={k:>3} | LightGBM (300k):     Test F1={res['test_macro_f1']:.4f}, Test OA={res['test_oa']:.4f} ({dt}s)", flush=True)
            state["runs"][f"LightGBM (300k)__k{k}"] = {"k": k, "model": "LightGBM (300k)", "train_eval_sec": dt, "selected_bands": sel, **res}
            save_state(state)

        if run_rf:
            t2 = time.time()
            m = make_rf(verbose=1)
            m.fit(X_sub[:, sel], y_sub)
            res = evaluate_model(m, X_val[:, sel], y_val, X_test[:, sel], y_test)
            dt = round(time.time() - t2, 2)
            print(f"  k={k:>3} | Random Forest(300k): Test F1={res['test_macro_f1']:.4f}, Test OA={res['test_oa']:.4f} ({dt}s)", flush=True)
            state["runs"][f"Random Forest (300k)__k{k}"] = {"k": k, "model": "Random Forest (300k)", "train_eval_sec": dt, "selected_bands": sel, **res}
            save_state(state)

    print(f"\nDone ({(time.time()-t0)/60:.1f} min). Run 'python src\\plot_results.py' to update figures.", flush=True)


if __name__ == "__main__":
    main()
