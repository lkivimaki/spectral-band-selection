#!/usr/bin/env python3
"""Lightweight Random Forest k=3 beam-search sensitivity check for Roihu.

Uses roihu_utils.py for SLURM-safe threading, train.npz/val.npz pixel cache loading,
official EnMAP wavelength metadata (VNIR <= 1000.0 nm), class_weight="balanced",
candidate-level joblib.Parallel(prefer="processes") with n_jobs=1 per RF worker,
and atomic JSON output.

Usage:
  python src/roihu_exp2_beam_rf.py \
      --mode vnir_only --k 3 --beam-width 3 --n-jobs 16 \
      --out results/roihu/exp2/beam_rf_vnir_only_seed42.json
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from roihu_utils import (
    RANDOM_SEED,
    get_n_jobs,
    load_metadata,
    load_pixel_cache,
    save_json_atomic,
    stratified_subsample,
)


def _eval_bands_worker(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    cand: tuple[int, ...],
    n_estimators: int,
    max_depth: int | None,
    max_samples: float | None,
    class_weight: str | None,
    seed: int,
) -> tuple[float, list[int]]:
    """Single-threaded RF worker for one candidate band tuple."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    cols = list(cand)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_samples=max_samples,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(X_tr[:, cols], y_tr)
    preds = clf.predict(X_va[:, cols])
    return float(f1_score(y_va, preds, average="macro")), cols


def main() -> None:
    p = argparse.ArgumentParser(description="Lightweight RF k=3 beam-search sensitivity check for Roihu.")
    p.add_argument("--mode", choices=["vnir_only", "vnir_swir"], default="vnir_swir")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--beam-width", type=int, default=3)
    p.add_argument("--subsample", type=int, default=150_000)
    p.add_argument("--val-subsample", type=int, default=150_000)
    p.add_argument("--n-estimators", type=int, default=50)
    p.add_argument("--max-depth", type=int, default=15)
    p.add_argument("--max-samples", type=float, default=0.5)
    p.add_argument("--class-weight", default="balanced", choices=["balanced", "none"])
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--n-jobs", type=int, default=None, help="Parallel workers (defaults to SLURM_CPUS_PER_TASK).")
    p.add_argument("--out", type=Path, required=True, help="Atomic output JSON path.")
    args = p.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    class_weight = None if args.class_weight == "none" else args.class_weight
    bands_df, _ = load_metadata()

    if args.mode == "vnir_only":
        det_csv = Path(__file__).resolve().parents[1] / "metadata" / "enmap_bands_with_detector.csv"
        det_df = pd.read_csv(det_csv)
        candidate_pool = det_df.loc[det_df["detector"] == "VNIR", "idx"].astype(int).tolist()
    else:
        candidate_pool = list(range(len(bands_df)))

    t0 = time.time()
    X_train_full, y_train_full, X_val_full, y_val_full, _, _ = load_pixel_cache()
    if args.subsample <= 0 or args.subsample >= len(y_train_full):
        X_tr, y_tr = X_train_full.astype(np.float32, copy=False), y_train_full
    else:
        X_tr, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.subsample, seed=args.seed)
        X_tr = X_tr.astype(np.float32, copy=False)

    if args.val_subsample <= 0 or args.val_subsample >= len(y_val_full):
        X_va, y_va = X_val_full.astype(np.float32, copy=False), y_val_full
    else:
        X_va, y_va = stratified_subsample(X_val_full, y_val_full, n_samples=args.val_subsample, seed=args.seed + 1)
        X_va = X_va.astype(np.float32, copy=False)

    del X_train_full, y_train_full, X_val_full, y_val_full
    print(
        f"[Roihu RF Beam] mode={args.mode} train={X_tr.shape} val={X_va.shape} "
        f"pool={len(candidate_pool)} beam_width={args.beam_width} k={args.k} "
        f"class_weight={class_weight} n_jobs={n_jobs}",
        flush=True,
    )

    beam: list[tuple[int, ...]] = [()]
    history: dict[str, list[dict]] = {}

    for step in range(1, args.k + 1):
        step_t0 = time.time()
        candidates = sorted(
            {
                tuple(sorted(prefix + (b,)))
                for prefix in beam
                for b in candidate_pool
                if b not in prefix
            }
        )
        print(f"  [k={step}/{args.k}] Evaluating {len(candidates)} candidates across {n_jobs} workers...", flush=True)
        scored: list[tuple[float, list[int]]] = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_eval_bands_worker)(
                X_tr,
                y_tr,
                X_va,
                y_va,
                cand,
                args.n_estimators,
                args.max_depth,
                args.max_samples,
                class_weight,
                args.seed,
            )
            for cand in candidates
        )
        scored.sort(key=lambda x: x[0], reverse=True)
        beam = [tuple(b) for _, b in scored[: args.beam_width]]
        history[f"k{step}"] = [
            {
                "bands": b,
                "center_wavelengths_nm": [float(bands_df.loc[i, "center_nm"]) for i in b],
                "val_macro_f1": s,
            }
            for s, b in scored[:10]
        ]
        win_bands = scored[0][1]
        win_wls = [round(float(bands_df.loc[i, "center_nm"]), 1) for i in win_bands]
        print(
            f"  WINNER k={step}: bands={win_bands} ({win_wls} nm) "
            f"val_macro_f1={scored[0][0]:.4f} ({time.time() - step_t0:.1f}s)",
            flush=True,
        )

    best_entry = history[f"k{args.k}"][0]
    payload = {
        "experiment": "exp2_beam_rf_sensitivity",
        "mode": args.mode,
        "candidate_count": len(candidate_pool),
        "n_jobs": n_jobs,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "elapsed_sec": round(time.time() - t0, 1),
        "best_bands": best_entry["bands"],
        "best_center_wavelengths_nm": best_entry["center_wavelengths_nm"],
        "best_val_macro_f1": best_entry["val_macro_f1"],
        "top10_per_step": history,
    }
    save_json_atomic(payload, args.out)
    print(f"Saved -> {args.out} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
