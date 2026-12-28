"""Export full-3.63M seed=42 test prediction vectors (.npy.gz) for offline paired significance tests.

Trains a specified canonical model (narrow-band EnMAP or ESA S2A SRF-convolved) on 100% of
train.npz (3,631,080 px), predicts on 100% of test.npz (1,050,536 px), and atomically writes:
  - results/roihu/exp5/pred_<tag>_seed42.npy.gz  (~300 KB gzipped uint8 vector)
  - results/roihu/exp5/meta_<tag>_seed42.json    (Test Macro F1, Test OA, bands, params)

Enables offline 360-patch bootstrap 95% CIs, paired Wilcoxon/McNemar significance tests,
and spatial error maps locally while Roihu is offline.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from roihu_exp5_preds import OUT_DIR, save_npy_gz_atomic
from roihu_utils import (
    RANDOM_SEED,
    RESULTS_DIR,
    get_n_jobs,
    load_metadata,
    load_params_override,
    load_pixel_cache,
    make_lgbm,
    make_rf,
    resolve_band_indices,
    save_json_atomic,
)
from s2_srf import build_s2_srf_matrix, project_in_chunks, resolve_s2_bands


ROIHU = RESULTS_DIR / "roihu"

# Registry of canonical models to export (12 existing narrow-band + 12 S2A SRF-convolved).
TAG_REGISTRY: dict[str, dict[str, Any]] = {
    # --- Existing narrow-band baselines & Exp 2.3 checkpoints ---
    "s2_rgb_lgbm":       {"model": "lgbm", "bands": "15,29,47", "params": ROIHU / "tune_k3" / "lgbm_k3_s2_rgb_tuned.json"},
    "s2_cir_lgbm":       {"model": "lgbm", "bands": "29,47,71", "params": ROIHU / "tune_k3" / "lgbm_k3_s2_cir_tuned.json"},
    "s2_re_lgbm":        {"model": "lgbm", "bands": "53,58,74", "params": ROIHU / "tune_k3" / "lgbm_k3_s2_re_tuned.json"},
    "beam_vnir_k5_lgbm":  {"model": "lgbm", "from_json": ROIHU / "exp2" / "beam_vnir_only_k20_seed42.json", "k": 5, "params": ROIHU / "tune_intersection" / "lgbm_beam_vnir_only_k5_tuned.json"},
    "beam_vnir_k10_lgbm": {"model": "lgbm", "from_json": ROIHU / "exp2" / "beam_vnir_only_k20_seed42.json", "k": 10, "params": ROIHU / "tune_intersection" / "lgbm_beam_vnir_only_k10_tuned.json"},
    "beam_vs_k10_lgbm":   {"model": "lgbm", "from_json": ROIHU / "exp2" / "beam_vnir_swir_k20_seed42.json", "k": 10, "params": ROIHU / "tune_intersection" / "lgbm_beam_vnir_swir_k10_tuned.json"},
    "beam_vs_k20_lgbm":  {"model": "lgbm", "from_json": ROIHU / "exp2" / "beam_vnir_swir_k20_seed42.json", "k": 20, "params": ROIHU / "tune_intersection" / "lgbm_beam_vnir_swir_k20_tuned.json"},
    "s2_rgb_rf":         {"model": "rf",   "bands": "15,29,47", "params": ROIHU / "tune_k3" / "rf_k3_s2_rgb_tuned.json"},
    "s2_cir_rf":         {"model": "rf",   "bands": "29,47,71", "params": ROIHU / "tune_k3" / "rf_k3_s2_cir_tuned.json"},
    "s2_re_rf":          {"model": "rf",   "bands": "53,58,74", "params": ROIHU / "tune_k3" / "rf_k3_s2_re_tuned.json"},
    "beam_vnir_k5_rf":   {"model": "rf",   "from_json": ROIHU / "exp2" / "beam_rf_vnir_only_k20_seed42.json", "k": 5, "params": ROIHU / "tune_intersection" / "rf_beam_vnir_only_k5_tuned.json"},
    "beam_vnir_k10_rf":  {"model": "rf",   "from_json": ROIHU / "exp2" / "beam_rf_vnir_only_k20_seed42.json", "k": 10, "params": ROIHU / "tune_intersection" / "rf_beam_vnir_only_k10_tuned.json"},
    "beam_vs_k10_rf":    {"model": "rf",   "from_json": ROIHU / "exp2" / "beam_rf_vnir_swir_k20_seed42.json", "k": 10, "params": ROIHU / "tune_intersection" / "rf_beam_vnir_swir_k10_tuned.json"},
    "beam_vs_k20_rf":    {"model": "rf",   "from_json": ROIHU / "exp2" / "beam_rf_vnir_swir_k20_seed42.json", "k": 20, "params": ROIHU / "tune_intersection" / "rf_beam_vnir_swir_k20_tuned.json"},
    # --- Official ESA Sentinel-2A SRF-convolved baselines ---
    "s2_srf_rgb_lgbm":   {"model": "lgbm", "s2_preset": "s2_srf_rgb",   "params": ROIHU / "tune_k3" / "lgbm_k3_s2_srf_rgb_tuned.json"},
    "s2_srf_cir_lgbm":   {"model": "lgbm", "s2_preset": "s2_srf_cir",   "params": ROIHU / "tune_k3" / "lgbm_k3_s2_srf_cir_tuned.json"},
    "s2_srf_re_lgbm":    {"model": "lgbm", "s2_preset": "s2_srf_re",    "params": ROIHU / "tune_k3" / "lgbm_k3_s2_srf_re_tuned.json"},
    "s2_srf_vnir8_lgbm": {"model": "lgbm", "s2_preset": "s2_srf_vnir8", "params": ROIHU / "tune_s2_srf_multi" / "lgbm_s2_srf_vnir8_tuned.json"},
    "s2_srf_land9_lgbm": {"model": "lgbm", "s2_preset": "s2_srf_land9", "params": ROIHU / "tune_s2_srf_multi" / "lgbm_s2_srf_land9_tuned.json"},
    "s2_srf_all11_lgbm": {"model": "lgbm", "s2_preset": "s2_srf_all11", "params": ROIHU / "tune_s2_srf_multi" / "lgbm_s2_srf_all11_tuned.json"},
    "s2_srf_rgb_rf":     {"model": "rf",   "s2_preset": "s2_srf_rgb",   "params": ROIHU / "tune_k3" / "rf_k3_s2_srf_rgb_tuned.json"},
    "s2_srf_cir_rf":     {"model": "rf",   "s2_preset": "s2_srf_cir",   "params": ROIHU / "tune_k3" / "rf_k3_s2_srf_cir_tuned.json"},
    "s2_srf_re_rf":      {"model": "rf",   "s2_preset": "s2_srf_re",    "params": ROIHU / "tune_k3" / "rf_k3_s2_srf_re_tuned.json"},
    "s2_srf_vnir8_rf":   {"model": "rf",   "s2_preset": "s2_srf_vnir8", "params": ROIHU / "tune_s2_srf_multi" / "rf_s2_srf_vnir8_tuned.json"},
    "s2_srf_land9_rf":   {"model": "rf",   "s2_preset": "s2_srf_land9", "params": ROIHU / "tune_s2_srf_multi" / "rf_s2_srf_land9_tuned.json"},
    "s2_srf_all11_rf":   {"model": "rf",   "s2_preset": "s2_srf_all11", "params": ROIHU / "tune_s2_srf_multi" / "rf_s2_srf_all11_tuned.json"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export seed=42 test predictions (.npy.gz) for paired significance tests.")
    parser.add_argument("--tag", choices=sorted(TAG_REGISTRY), required=True)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    cfg = TAG_REGISTRY[args.tag]
    model_key = cfg["model"]
    params_path = cfg["params"]
    params_override = load_params_override(params_path, model_key)
    n_jobs = get_n_jobs(args.n_jobs)
    bands_df, _ = load_metadata()

    X_tr_full, y_tr, X_va_full, y_va, X_te_full, y_te = load_pixel_cache()
    del X_va_full, y_va

    if "s2_preset" in cfg:
        s2_bands, _ = resolve_s2_bands(cfg["s2_preset"], None)
        W, srf_meta = build_s2_srf_matrix(bands_df, s2_bands)
        X_tr = project_in_chunks(X_tr_full, W)
        X_te = project_in_chunks(X_te_full, W)
        cols = None
        band_source = f"sentinel2a_srf_v4:{','.join(s2_bands)}"
        wls = [float(m["esa_cwl_nm"]) for m in srf_meta]
        k = len(s2_bands)
    else:
        cols, band_source = resolve_band_indices(cfg.get("bands"), cfg.get("from_json"), cfg.get("k"))
        X_tr = X_tr_full[:, cols]
        X_te = X_te_full[:, cols]
        wls = [float(bands_df.loc[b, "center_nm"]) for b in cols]
        k = len(cols)
    del X_tr_full, X_te_full
    gc.collect()

    print(
        f"[Roihu Preds Suite] tag={args.tag} model={model_key} k={k} source={band_source} "
        f"seed={args.seed} n_jobs={n_jobs} params={params_path}",
        flush=True,
    )

    t0 = time.time()
    if model_key == "lgbm":
        model = make_lgbm(seed=args.seed, n_jobs=n_jobs, params_override=params_override)
    else:
        model = make_rf(seed=args.seed, verbose=0, n_jobs=n_jobs, params_override=params_override)

    model.fit(X_tr, y_tr)
    fit_sec = round(time.time() - t0, 2)

    t1 = time.time()
    test_pred = model.predict(X_te).astype(np.uint8)
    pred_sec = round(time.time() - t1, 2)

    test_f1 = float(f1_score(y_te, test_pred, average="macro"))
    test_oa = float(accuracy_score(y_te, test_pred))

    pred_path = args.out_dir / f"pred_{args.tag}_seed{args.seed}.npy.gz"
    meta_path = args.out_dir / f"meta_{args.tag}_seed{args.seed}.json"
    save_npy_gz_atomic(test_pred, pred_path)

    meta = {
        "experiment": "exp5_test_preds_suite",
        "tag": args.tag,
        "model": model_key,
        "k": int(k),
        "band_source": band_source,
        "band_indices": cols,
        "wavelengths_nm": wls,
        "params_json": str(params_path),
        "params_override": params_override,
        "seed": int(args.seed),
        "n_jobs": int(n_jobs),
        "train_size": int(len(y_tr)),
        "test_size": int(len(y_te)),
        "test_macro_f1": round(test_f1, 6),
        "test_oa": round(test_oa, 6),
        "fit_sec": fit_sec,
        "pred_sec": pred_sec,
        "pred_file": pred_path.name,
        "pred_bytes_gz": int(pred_path.stat().st_size),
    }
    save_json_atomic(meta, meta_path)
    print(
        f"[Roihu Preds Suite Done] {args.tag} | Test F1={test_f1:.4f} | Test OA={test_oa*100:.2f}% | "
        f"fit={fit_sec}s pred={pred_sec}s | {meta['pred_bytes_gz']:,} B -> {pred_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
