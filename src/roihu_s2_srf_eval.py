"""Single SLURM array task for ESA Sentinel-2A SRF-convolved Baseline Evaluation on Roihu.

Mirrors roihu_exp2_eval_task.py (full 3.63M training split x 5 seeds, 100% official val/test,
optional 15x15 test confusion matrix, atomic JSON writes), projecting EnMAP 202-band spectra
through the official ESA Sentinel-2A tabulated 1 nm SRF (metadata/sentinel2a_srf_v4.csv,
detector-routed VNIR/SWIR).

Usage:
  python src/roihu_s2_srf_eval.py \
      --band-set-name s2_srf_rgb --s2-preset s2_srf_rgb \
      --model lgbm --seed 42 --n-jobs 16 --train-size 0 --save-cm \
      --params-json results/roihu/tune_k3/lgbm_k3_s2_srf_rgb_tuned.json \
      --output-json results/roihu/exp2_eval/lgbm_s2_srf_rgb_seed42.json
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from roihu_utils import (
    RANDOM_SEED,
    evaluate_model_extended,
    get_n_jobs,
    load_metadata,
    load_params_override,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roihu SLURM array task for ESA Sentinel-2A SRF-convolved baseline evaluation."
    )
    parser.add_argument("--band-set-name", type=str, required=True, help="Identifier/name for this band set.")
    parser.add_argument(
        "--s2-preset",
        type=str,
        default=None,
        help="Preset: s2_srf_rgb, s2_srf_cir, s2_srf_re, s2_srf_vnir8, s2_srf_land9, or s2_srf_all11.",
    )
    parser.add_argument("--s2-bands", type=str, default=None, help='Comma-separated S2 bands, e.g. "B2,B3,B4".')
    parser.add_argument("--model", choices=["lgbm", "rf"], required=True)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU cores (defaults to SLURM_CPUS_PER_TASK).")
    parser.add_argument("--train-size", type=int, default=0, help="Training pixels (0 = 100%% of 3.63M).")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--save-cm", action="store_true", help="Include 15x15 test_confusion_matrix in output JSON.")
    parser.add_argument("--params-json", type=Path, default=None, help="Optional tuned hyperparameter JSON.")
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    s2_bands, preset_key = resolve_s2_bands(args.s2_preset, args.s2_bands)
    params_override = load_params_override(args.params_json, args.model)
    bands_df, classes_meta = load_metadata()
    W, srf_meta = build_s2_srf_matrix(bands_df, s2_bands)
    cwls = [float(m["esa_cwl_nm"]) for m in srf_meta]
    fwhms = [float(m["esa_fwhm_nm"]) for m in srf_meta]

    print(
        f"[Roihu Exp2 S2-SRF Eval] set={args.band_set_name!r} preset={preset_key} bands={s2_bands} "
        f"({[round(w, 1) for w in cwls]} nm, FWHM={[round(f, 1) for f in fwhms]} nm) "
        f"enmap_bands/ch={[m['n_contributing_enmap_bands'] for m in srf_meta]} "
        f"model={args.model} seed={args.seed} train_size={args.train_size} n_jobs={n_jobs} "
        f"params_json={args.params_json}",
        flush=True,
    )

    X_train_full, y_train_full, X_val, y_val, X_test, y_test = load_pixel_cache()
    if args.train_size <= 0 or args.train_size >= len(y_train_full):
        X_tr_sim = project_in_chunks(X_train_full, W)
        y_tr = y_train_full
    else:
        X_sub, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=args.seed)
        X_tr_sim = project_in_chunks(X_sub, W)
        del X_sub
    X_val_sim = project_in_chunks(X_val, W)
    X_test_sim = project_in_chunks(X_test, W)
    del X_train_full, X_val, X_test
    gc.collect()

    t0 = time.time()
    if args.model == "lgbm":
        model = make_lgbm(seed=args.seed, n_jobs=n_jobs, params_override=params_override)
    else:
        model = make_rf(seed=args.seed, verbose=0, n_jobs=n_jobs, params_override=params_override)

    model.fit(X_tr_sim, y_tr)
    metrics = evaluate_model_extended(model, X_val_sim, y_val, X_test_sim, y_test, include_cm=args.save_cm)
    elapsed = round(time.time() - t0, 2)

    payload = {
        "experiment": "exp2_eval_s2_srf",
        "band_set": args.band_set_name,
        "s2_preset": preset_key,
        "s2_bands": s2_bands,
        "model": args.model,
        "seed": args.seed,
        "train_size": int(len(y_tr)),
        "requested_train_size": int(args.train_size),
        "val_size": int(len(y_val)),
        "test_size": int(len(y_test)),
        "n_jobs": int(n_jobs),
        "k": len(s2_bands),
        "band_source": f"sentinel2a_srf_v4:{','.join(s2_bands)}",
        "band_indices": None,
        "wavelengths_nm": cwls,
        "esa_fwhm_nm": fwhms,
        "srf_source": SRF_SOURCE_DOC,
        "srf_details": srf_meta,
        "params_json": str(args.params_json) if args.params_json is not None else None,
        "params_override": params_override,
        "class_names": [c["name"] for c in classes_meta],
        "train_eval_sec": elapsed,
        **metrics,
    }

    save_json_atomic(payload, args.output_json)
    print(
        f"[Roihu Exp2 S2-SRF Done] {args.band_set_name} | {args.model} seed={args.seed} | "
        f"Val F1={metrics['val_macro_f1']:.4f} | Test F1={metrics['test_macro_f1']:.4f} | "
        f"Test OA={metrics['test_oa']*100:.2f}% | {elapsed}s -> {args.output_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
