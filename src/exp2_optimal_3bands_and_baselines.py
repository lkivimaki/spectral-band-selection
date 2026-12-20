r"""Experiments 2 & 3 (RQ2 & RQ3): Optimal 3-band selection & baseline comparison.

Steps:
  1. Load Experiment 1's empirical Top-100 bands (418-2446 nm) and its <= 1000 nm
     strict VNIR-only subset (56 bands).
  2. Run Beam Search (width=5) on fast 50k/50k train/val splits, then tie-break
     top-10 triplets on 150k train + 100% of val (516k px) — zero test leakage.
  3. Evaluate all 5 three-band sets (Optimal VNIR+SWIR, Optimal VNIR-only,
     Standard Green-Red-NIR, Standard RGB, Naive Top-3 Gain) on 100% of test
     using LightGBM (300k) and Random Forest (300k).

Usage (inside activated .venv):
  python src\exp2_optimal_3bands_and_baselines.py              # run search + eval
  python src\exp2_optimal_3bands_and_baselines.py --only-search
  python src\exp2_optimal_3bands_and_baselines.py --only-eval
  python src\exp2_optimal_3bands_and_baselines.py --only-cm    # save 15x15 confusion matrix (~70s)
  python src\plot_results.py                                   # regenerate figures
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from tqdm import tqdm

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


EXP1_JSON = RESULTS_DIR / "exp1_band_reduction.json"
JSON_PATH = RESULTS_DIR / "exp2_3band_results.json"
CSV_PATH = RESULTS_DIR / "exp2_3band_results.csv"

TOP_N_CANDIDATES = 100
BEAM_WIDTH = 5
TOP_TRIPLETS_VERIFY = 10
BEAM_TRAIN_SIZE = 50_000
BEAM_VAL_SIZE = 50_000
VERIFY_TRAIN_SIZE = 150_000


def score_fast(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, cols: list[int]) -> float:
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=15,
        n_estimators=50,
        learning_rate=0.10,
        num_leaves=31,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_tr[:, cols], y_tr)
    return float(f1_score(y_va, clf.predict(X_va[:, cols]), average="macro"))


def beam_search_3bands(
    X_bt, y_bt, X_bv, y_bv, X_vt, y_vt, X_val_full, y_val_full,
    candidates: list[int], bands_df: pd.DataFrame, label: str,
) -> dict:
    """Beam search (width=5) for 3 complementary bands, finalized on 100% of val."""
    print(f"\n[RQ2 Beam Search: {label}] {len(candidates)} candidates, beam width={BEAM_WIDTH}", flush=True)
    t_start = time.time()

    # Step 1: 1-band candidates -> top-5 beam
    s1 = [(score_fast(X_bt, y_bt, X_bv, y_bv, [c]), (c,)) for c in tqdm(candidates, desc=f"{label} 1/3", unit="band")]
    beam1 = sorted(s1, reverse=True)[:BEAM_WIDTH]

    # Step 2: Expand top-5 single bands -> unique pairs -> top-5 pairs
    pairs = sorted({tuple(sorted((b1, c))) for _, (b1,) in beam1 for c in candidates if c != b1})
    s2 = [(score_fast(X_bt, y_bt, X_bv, y_bv, list(p)), p) for p in tqdm(pairs, desc=f"{label} 2/3", unit="pair")]
    beam2 = sorted(s2, reverse=True)[:BEAM_WIDTH]

    # Step 3: Expand top-5 pairs -> unique triplets -> top-10 triplets
    triplets = sorted({tuple(sorted((p[0], p[1], c))) for _, p in beam2 for c in candidates if c not in p})
    s3 = [(score_fast(X_bt, y_bt, X_bv, y_bv, list(t)), t) for t in tqdm(triplets, desc=f"{label} 3/3", unit="triplet")]
    top10 = sorted(s3, reverse=True)[:TOP_TRIPLETS_VERIFY]

    # Step 4: Tie-break top-10 triplets on 150k train + 100% of val (516k px)
    verified = []
    for fast_sc, trip in top10:
        cols = list(trip)
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=15, n_estimators=150, learning_rate=0.06,
            num_leaves=63, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
        )
        clf.fit(X_vt[:, cols], y_vt)
        full_val_f1 = float(f1_score(y_val_full, clf.predict(X_val_full[:, cols]), average="macro"))
        verified.append({
            "band_indices": cols,
            "center_wavelengths_nm": [float(bands_df.loc[b, "center_nm"]) for b in cols],
            "native_fwhm_nm": [float(bands_df.loc[b, "fwhm_nm"]) for b in cols],
            "beam_fast_val_f1": fast_sc,
            "full_val_macro_f1": full_val_f1,
        })

    verified.sort(key=lambda d: d["full_val_macro_f1"], reverse=True)
    win = verified[0]
    elapsed = round(time.time() - t_start, 2)
    print(f"  WINNER [{label}]: {win['band_indices']} ({[round(w, 1) for w in win['center_wavelengths_nm']]} nm) -> Val F1={win['full_val_macro_f1']:.4f}", flush=True)

    return {
        "candidate_count": len(candidates),
        "band_indices": win["band_indices"],
        "center_wavelengths_nm": win["center_wavelengths_nm"],
        "native_fwhm_nm": win["native_fwhm_nm"],
        "winner_full_val_macro_f1": win["full_val_macro_f1"],
        "search_sec": elapsed,
        "top10_verified_triplets": verified,
    }


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    rows = [
        {
            "band_set": r["band_set"],
            "model": r["model"],
            "wavelengths_nm": ", ".join(f"{w:.1f}" for w in r["wavelengths_nm"]),
            "val_macro_f1": r["val_macro_f1"],
            "val_oa": r["val_oa"],
            "test_macro_f1": r["test_macro_f1"],
            "test_oa": r["test_oa"],
            "train_eval_sec": r["train_eval_sec"],
        }
        for r in state.get("evaluations", {}).values()
    ]
    if rows:
        pd.DataFrame(rows).to_csv(CSV_PATH, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiments 2 & 3 (RQ2 & RQ3): Top-100 Beam Search & Evaluation.")
    parser.add_argument("--only-search", action="store_true", help="Run only RQ2 Beam Search.")
    parser.add_argument("--only-eval", action="store_true", help="Run only RQ3 Test evaluation.")
    parser.add_argument("--only-cm", action="store_true", help="Compute and save 15x15 test confusion matrix for Optimal 3-Band (VNIR-only) LightGBM.")
    args = parser.parse_args()

    bands_df, classes_meta = load_metadata()
    exp1 = json.loads(EXP1_JSON.read_text(encoding="utf-8"))
    run_search = args.only_search or (not args.only_eval and not args.only_cm)
    run_eval = args.only_eval or (not args.only_search and not args.only_cm)
    run_cm_only = args.only_cm

    state = (
        json.loads(JSON_PATH.read_text(encoding="utf-8"))
        if JSON_PATH.exists() and not run_search
        else {
            "config": {
                "method": "Empirical Top-100 (Exp 1 Gain) + Beam Search (width=5) + Full-Val Top-10 Verification",
                "random_seed": RANDOM_SEED,
                "top_n_candidates": TOP_N_CANDIDATES,
                "beam_width": BEAM_WIDTH,
                "eval_subsample": SUBSAMPLE_SIZE,
                "class_names": [c["name"] for c in classes_meta],
            },
            "selected_3band_sets": {},
            "evaluations": {},
        }
    )

    t0 = time.time()
    X_train_full, y_train_full, X_val, y_val, X_test, y_test = load_pixel_cache()
    wls_all = bands_df["center_nm"].to_numpy(dtype=np.float64)

    # Part A: RQ2 Beam Search (strictly train + val)
    if run_search:
        X_bt, y_bt = stratified_subsample(X_train_full, y_train_full, BEAM_TRAIN_SIZE)
        X_bv, y_bv = stratified_subsample(X_val, y_val, BEAM_VAL_SIZE)
        X_vt, y_vt = stratified_subsample(X_train_full, y_train_full, VERIFY_TRAIN_SIZE)

        cands_all = sorted(exp1["ranked_band_indices_all_202"][:TOP_N_CANDIDATES])
        cands_vnir = [b for b in cands_all if float(bands_df.loc[b, "center_nm"]) <= 1000.0]

        state["selected_3band_sets"]["Optimal 3-Band (VNIR+SWIR)"] = beam_search_3bands(
            X_bt, y_bt, X_bv, y_bv, X_vt, y_vt, X_val, y_val, cands_all, bands_df, "VNIR+SWIR"
        )
        save_state(state)

        state["selected_3band_sets"]["Optimal 3-Band (VNIR-only)"] = beam_search_3bands(
            X_bt, y_bt, X_bv, y_bv, X_vt, y_vt, X_val, y_val, cands_vnir, bands_df, "VNIR-only"
        )
        save_state(state)

    # Part B: RQ3 Head-to-head evaluation on untouched test set
    if run_eval:
        nearest = lambda nm: int(np.argmin(np.abs(wls_all - nm)))
        band_sets = {
            "Optimal 3-Band (VNIR+SWIR)": state["selected_3band_sets"]["Optimal 3-Band (VNIR+SWIR)"]["band_indices"],
            "Optimal 3-Band (VNIR-only)": state["selected_3band_sets"]["Optimal 3-Band (VNIR-only)"]["band_indices"],
            "Standard Green-Red-NIR": [nearest(560), nearest(660), nearest(840)],
            "Standard RGB": [nearest(660), nearest(560), nearest(490)],
            "Naive Top-3 Gain (Exp 1)": exp1["ranked_band_indices_all_202"][:3],
        }
        X_sub, y_sub = stratified_subsample(X_train_full, y_train_full, SUBSAMPLE_SIZE)

        for bname, cols in band_sets.items():
            wls = [float(bands_df.loc[c, "center_nm"]) for c in cols]
            print(f"\n=== {bname} ({[round(w, 1) for w in wls]} nm) ===", flush=True)
            for mname, factory in [("LightGBM (300k)", make_lgbm), ("Random Forest (300k)", make_rf)]:
                t1 = time.time()
                m = factory()
                m.fit(X_sub[:, cols], y_sub)
                res = evaluate_model(m, X_val[:, cols], y_val, X_test[:, cols], y_test)
                if bname == "Optimal 3-Band (VNIR-only)" and mname == "LightGBM (300k)":
                    cm = confusion_matrix(y_test, m.predict(X_test[:, cols]), labels=list(range(15)))
                    res["test_confusion_matrix"] = cm.tolist()
                dt = round(time.time() - t1, 2)
                print(f"  {mname:<20}: Test F1={res['test_macro_f1']:.4f}, Test OA={res['test_oa']:.4f} ({dt}s)", flush=True)
                state["evaluations"][f"{bname}__{mname}"] = {
                    "band_set": bname, "model": mname, "band_indices": cols,
                    "wavelengths_nm": wls, "train_eval_sec": dt, **res,
                }
                save_state(state)

    if run_cm_only:
        bname = "Optimal 3-Band (VNIR-only)"
        mname = "LightGBM (300k)"
        key = f"{bname}__{mname}"
        cols = state["selected_3band_sets"][bname]["band_indices"]
        X_sub, y_sub = stratified_subsample(X_train_full, y_train_full, SUBSAMPLE_SIZE)
        t1 = time.time()
        m = make_lgbm()
        m.fit(X_sub[:, cols], y_sub)
        test_pred = m.predict(X_test[:, cols])
        cm = confusion_matrix(y_test, test_pred, labels=list(range(15)))
        test_f1 = float(f1_score(y_test, test_pred, average="macro"))
        dt = round(time.time() - t1, 2)
        state["evaluations"][key]["test_confusion_matrix"] = cm.tolist()
        save_state(state)
        print(f"\nSaved 15x15 test confusion matrix for {key} (Test Macro F1={test_f1:.4f}, {dt}s)", flush=True)
        # Print top-10 off-diagonal row-normalized confusion pairs for quick inspection
        cnames = [c["name"] for c in classes_meta]
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        pairs = [
            (row_pct[i, j], cnames[i], cnames[j], int(cm[i, j]))
            for i in range(15) for j in range(15) if i != j
        ]
        pairs.sort(reverse=True)
        print("Top-10 off-diagonal confusions (true -> predicted):")
        for pct, tname, pname, cnt in pairs[:10]:
            print(f"  {tname:36s} -> {pname:36s}: {pct:5.1f}% ({cnt:,} px)")

    print(f"\nDone ({(time.time()-t0)/60:.1f} min). Run 'python src\\plot_results.py' to update figures.", flush=True)


if __name__ == "__main__":
    main()
