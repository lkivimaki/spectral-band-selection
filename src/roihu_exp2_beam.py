"""Wide Beam Search over ALL 202 bands & ALL VNIR (<= 1000 nm) bands for k = 3, 4, 5 on Roihu.

Parallelizes candidate evaluation inside each beam step (k = 1 -> 2 -> 3 -> 4 -> 5)
using joblib.Parallel with n_jobs=1 per LightGBM worker to eliminate thread thrashing.
At each k in [3, 4, 5], tie-breaks top-15 candidate k-tuples on 300k train + 100% val
(516,652 px) with zero test-set leakage.

Usage:
  python src/roihu_exp2_beam.py \
      --mode vnir_swir --seed 42 --beam-width 10 --max-k 5 --n-jobs 32 \
      --output-json results/roihu/exp2/beam_vnir_swir_seed42.json
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from roihu_utils import (
    RANDOM_SEED,
    get_n_jobs,
    load_metadata,
    load_pixel_cache,
    save_json_atomic,
    stratified_subsample,
)


BEAM_TRAIN_SIZE = 100_000
BEAM_VAL_SIZE = 100_000
VERIFY_TRAIN_SIZE = 300_000
TOP_TUPLES_VERIFY = 15


def _score_fast_worker(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    cols: tuple[int, ...],
    seed: int,
) -> tuple[float, tuple[int, ...]]:
    """Single-threaded fast LightGBM worker for one candidate band tuple."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    col_list = list(cols)
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=15,
        n_estimators=50,
        learning_rate=0.10,
        num_leaves=31,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    clf.fit(X_tr[:, col_list], y_tr)
    pred = clf.predict(X_va[:, col_list])
    score = float(f1_score(y_va, pred, average="macro"))
    return score, cols


def _verify_tuple_worker(
    X_vt_cols: np.ndarray,
    y_vt: np.ndarray,
    X_val_cols: np.ndarray,
    y_val_full: np.ndarray,
    cols: tuple[int, ...],
    fast_score: float,
    seed: int,
    worker_threads: int,
) -> dict:
    """Tie-break verification on 300k stratified train + 100% validation set (516,652 px)."""
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=15,
        n_estimators=150,
        learning_rate=0.06,
        num_leaves=63,
        class_weight="balanced",
        random_state=seed,
        n_jobs=worker_threads,
        verbose=-1,
    )
    clf.fit(X_vt_cols, y_vt)
    pred = clf.predict(X_val_cols)
    full_val_f1 = float(f1_score(y_val_full, pred, average="macro"))
    return {
        "band_indices": [int(b) for b in cols],
        "beam_fast_val_f1": float(fast_score),
        "full_val_macro_f1": full_val_f1,
    }


def attach_band_metadata(entry: dict, bands_df: pd.DataFrame) -> dict:
    cols = entry["band_indices"]
    return {
        "band_indices": cols,
        "center_wavelengths_nm": [float(bands_df.loc[b, "center_nm"]) for b in cols],
        "native_fwhm_nm": [float(bands_df.loc[b, "fwhm_nm"]) for b in cols],
        "beam_fast_val_f1": entry["beam_fast_val_f1"],
        "full_val_macro_f1": entry["full_val_macro_f1"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Roihu Wide Beam Search over ALL 202 / VNIR bands (k=3,4,5).")
    parser.add_argument("--mode", choices=["vnir_swir", "vnir_only"], required=True)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--max-k", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=None, help="Parallel worker count (defaults to SLURM_CPUS_PER_TASK).")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if args.max_k < 1:
        raise ValueError(f"--max-k must be >= 1, got {args.max_k}")

    n_jobs = get_n_jobs(args.n_jobs)
    bands_df, _ = load_metadata()
    detector_csv = bands_df.attrs.get("detector_csv") or (Path(__file__).resolve().parents[1] / "metadata" / "enmap_bands_with_detector.csv")
    if args.mode == "vnir_swir":
        candidates = list(range(len(bands_df)))
    else:
        det_df = pd.read_csv(detector_csv)
        candidates = det_df.loc[det_df["detector"] == "VNIR", "idx"].astype(int).tolist()

    print(
        f"[Roihu Exp2 Beam] mode={args.mode} candidates={len(candidates)} "
        f"beam_width={args.beam_width} max_k={args.max_k} seed={args.seed} n_jobs={n_jobs}",
        flush=True,
    )

    t_start = time.time()
    X_train_full, y_train_full, X_val_full, y_val_full, _, _ = load_pixel_cache()
    X_bt, y_bt = stratified_subsample(X_train_full, y_train_full, n_samples=BEAM_TRAIN_SIZE, seed=args.seed)
    X_bv, y_bv = stratified_subsample(X_val_full, y_val_full, n_samples=BEAM_VAL_SIZE, seed=args.seed)
    X_vt, y_vt = stratified_subsample(X_train_full, y_train_full, n_samples=VERIFY_TRAIN_SIZE, seed=args.seed)
    del X_train_full, y_train_full

    payload: dict = {
        "experiment": "exp2_beam",
        "mode": args.mode,
        "seed": args.seed,
        "beam_width": args.beam_width,
        "max_k": args.max_k,
        "n_jobs": n_jobs,
        "candidate_count": len(candidates),
        "candidate_band_indices": candidates,
        "beam_train_size": int(len(y_bt)),
        "beam_val_size": int(len(y_bv)),
        "verify_train_size": int(len(y_vt)),
        "verify_val_size": int(len(y_val_full)),
        "top_tuples_verify": TOP_TUPLES_VERIFY,
        "results_by_k": {},
        "beam_history": {},
    }

    beam: list[tuple[float, tuple[int, ...]]] = []

    for k in range(1, args.max_k + 1):
        t_step = time.time()
        if k == 1:
            candidate_tuples = [(c,) for c in candidates]
        else:
            candidate_tuples = sorted(
                {tuple(sorted(tup + (c,))) for _, tup in beam for c in candidates if c not in tup}
            )

        print(
            f"  [k={k}/{args.max_k}] Evaluating {len(candidate_tuples)} candidates across {n_jobs} workers...",
            flush=True,
        )
        scored: list[tuple[float, tuple[int, ...]]] = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_score_fast_worker)(X_bt, y_bt, X_bv, y_bv, tup, args.seed)
            for tup in candidate_tuples
        )
        scored.sort(key=lambda item: item[0], reverse=True)
        beam = scored[: args.beam_width]
        step_beam_sec = round(time.time() - t_step, 2)

        payload["beam_history"][str(k)] = {
            "n_candidates_evaluated": len(candidate_tuples),
            "beam_sec": step_beam_sec,
            "top_beam": [
                {
                    "band_indices": [int(b) for b in tup],
                    "center_wavelengths_nm": [float(bands_df.loc[b, "center_nm"]) for b in tup],
                    "beam_fast_val_f1": float(sc),
                }
                for sc, tup in beam
            ],
        }
        print(
            f"  [k={k}/{args.max_k}] Best fast Val F1={beam[0][0]:.4f} "
            f"bands={list(beam[0][1])} ({step_beam_sec}s)",
            flush=True,
        )

        if k >= 3:
            t_ver = time.time()
            top_k_verify = scored[:TOP_TUPLES_VERIFY]
            n_ver_workers = min(n_jobs, len(top_k_verify))
            threads_per_worker = max(1, n_jobs // max(1, n_ver_workers))
            print(
                f"  [k={k} verify] Tie-breaking top-{len(top_k_verify)} on 300k train + 100% val "
                f"({n_ver_workers} workers x {threads_per_worker} threads)...",
                flush=True,
            )
            verified_raw: list[dict] = Parallel(n_jobs=n_ver_workers, prefer="processes")(
                delayed(_verify_tuple_worker)(
                    X_vt[:, list(tup)],
                    y_vt,
                    X_val_full[:, list(tup)],
                    y_val_full,
                    tup,
                    fast_sc,
                    args.seed,
                    threads_per_worker,
                )
                for fast_sc, tup in top_k_verify
            )
            verified = [attach_band_metadata(v, bands_df) for v in verified_raw]
            verified.sort(key=lambda d: d["full_val_macro_f1"], reverse=True)
            win = verified[0]
            verify_sec = round(time.time() - t_ver, 2)

            payload["results_by_k"][str(k)] = {
                "k": k,
                "band_indices": win["band_indices"],
                "center_wavelengths_nm": win["center_wavelengths_nm"],
                "native_fwhm_nm": win["native_fwhm_nm"],
                "winner_full_val_macro_f1": win["full_val_macro_f1"],
                "n_candidates_evaluated": len(candidate_tuples),
                "beam_sec": step_beam_sec,
                "verify_sec": verify_sec,
                "top15_verified_tuples": verified,
            }
            payload["search_sec"] = round(time.time() - t_start, 2)
            save_json_atomic(payload, args.output_json)
            print(
                f"  [k={k} WINNER] {win['band_indices']} "
                f"({[round(w, 1) for w in win['center_wavelengths_nm']]} nm) -> "
                f"Full Val F1={win['full_val_macro_f1']:.4f} (verify {verify_sec}s)",
                flush=True,
            )

    payload["search_sec"] = round(time.time() - t_start, 2)
    save_json_atomic(payload, args.output_json)
    print(f"[Roihu Exp2 Beam Done] mode={args.mode} total={payload['search_sec']}s -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
