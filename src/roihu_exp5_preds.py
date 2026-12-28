"""Export full-3.63M seed=42 test predictions on Roihu for local Experiment 5 spatial error maps.

Trains one of the 4 canonical seed=42 models on 100% of train.npz (3,631,080 px), predicts on
100% of test.npz (1,050,536 px), and saves:
  - results/roihu/exp5/pred_<tag>_seed42.npy.gz  (gzipped uint8 vector, ~300 KB; not .npz so cwrsync pulls it)
  - results/roihu/exp5/meta_<tag>_seed42.json    (verified Test Macro F1, Test OA, bands, params)

Tags:
  202_band_lgbm : All 202 bands, LGBM k=202 defaults
  3_band_lgbm   : Locked VNIR [54,57,74], lgbm_k3_vnir_tuned.json
  202_band_rf   : All 202 bands, RF k=202 defaults
  3_band_rf     : Locked VNIR [54,57,74], rf_k3_vnir_tuned.json

Usage:
  python src/roihu_exp5_preds.py --tag 202_band_lgbm --n-jobs $SLURM_CPUS_PER_TASK
"""

from __future__ import annotations

import argparse
import gc
import gzip
import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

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


BEAM_VNIR_JSON = RESULTS_DIR / "roihu" / "exp2" / "beam_vnir_only_k20_seed42.json"
LGBM_K3_PARAMS = RESULTS_DIR / "roihu" / "tune_k3" / "lgbm_k3_vnir_tuned.json"
RF_K3_PARAMS = RESULTS_DIR / "roihu" / "tune_k3" / "rf_k3_vnir_tuned.json"
OUT_DIR = RESULTS_DIR / "roihu" / "exp5"


def save_npy_gz_atomic(arr: np.ndarray, out_path: Path) -> None:
    """Atomically write a gzipped .npy file so cwrsync pull transfers it cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with gzip.open(tmp_path, "wb", compresslevel=6) as fh:
            np.save(fh, arr)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Export full-3.63M test predictions on Roihu for Exp 5.")
    parser.add_argument(
        "--tag",
        choices=["202_band_lgbm", "3_band_lgbm", "202_band_rf", "3_band_rf"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--params-json", type=Path, default=None, help="Optional tuned-params JSON override for 202-band runs.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    bands_df, _ = load_metadata()

    model_key = "lgbm" if args.tag.endswith("lgbm") else "rf"
    is_k3 = args.tag.startswith("3_band")

    if is_k3:
        cols, band_source = resolve_band_indices(None, BEAM_VNIR_JSON, 3)
        params_path = LGBM_K3_PARAMS if model_key == "lgbm" else RF_K3_PARAMS
        params_override = load_params_override(params_path, model_key)
    else:
        cols = list(range(len(bands_df)))
        band_source = "all_202"
        params_path = args.params_json
        params_override = (
            load_params_override(params_path, model_key)
            if params_path is not None
            else None
        )

    print(
        f"[Roihu Exp5 Preds] tag={args.tag} model={model_key} k={len(cols)} "
        f"seed={args.seed} n_jobs={n_jobs} params={params_path}",
        flush=True,
    )

    X_tr_full, y_tr, X_va_full, y_va, X_te_full, y_te = load_pixel_cache()
    del X_va_full, y_va
    if is_k3:
        X_tr = X_tr_full[:, cols]
        X_te = X_te_full[:, cols]
        del X_tr_full, X_te_full
    else:
        X_tr = X_tr_full
        X_te = X_te_full
    gc.collect()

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
        "experiment": "exp5_test_preds",
        "tag": args.tag,
        "model": model_key,
        "k": len(cols),
        "band_source": band_source,
        "band_indices": cols,
        "wavelengths_nm": [float(bands_df.loc[b, "center_nm"]) for b in cols] if is_k3 else None,
        "params_json": str(params_path) if params_path is not None else None,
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
        f"[Roihu Exp5 Preds Done] {args.tag} | Test F1={test_f1:.4f} | Test OA={test_oa*100:.2f}% | "
        f"fit={fit_sec}s pred={pred_sec}s | {meta['pred_bytes_gz']:,} B -> {pred_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
