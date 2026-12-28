"""Single SLURM array task for RQ3 Head-to-Head Evaluation on Roihu (100% 3.63M x 5 seeds).

Usage:
  python src/roihu_exp2_eval_task.py \
      --band-set-name "Optimal 3-Band (VNIR-only)" \
      --band-indices "55,61,88" --model lgbm --seed 42 --n-jobs 16 --train-size 0 \
      --save-cm --params-json results/roihu/tune_k3/lgbm_k3_tuned.json \
      --output-json results/roihu/exp2_eval/vnir3_lgbm_seed42.json
"""

from __future__ import annotations

import argparse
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
    resolve_band_indices,
    save_json_atomic,
    stratified_subsample,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Roihu SLURM array task for Exp 2/RQ3 head-to-head evaluation.")
    parser.add_argument("--band-set-name", type=str, required=True, help="Human-readable name of band set.")
    parser.add_argument("--band-indices", type=str, default=None, help='Comma-separated band indices, e.g. "55,61,88".')
    parser.add_argument("--bands-from-json", type=Path, default=None, help="Optional Exp1/Exp2 JSON to extract k bands from.")
    parser.add_argument("--k", type=int, default=None, help="Band count k when using --bands-from-json.")
    parser.add_argument("--model", choices=["lgbm", "rf"], required=True)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None, help="CPU cores (defaults to SLURM_CPUS_PER_TASK).")
    parser.add_argument("--train-size", type=int, default=0, help="Training pixels (0 = 100%% of 3.63M).")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--save-cm", action="store_true", help="Include 15x15 test_confusion_matrix in output JSON.")
    parser.add_argument("--params-json", type=Path, default=None, help="Optional tuned hyperparameter JSON.")
    args = parser.parse_args()

    n_jobs = get_n_jobs(args.n_jobs)
    cols, band_source = resolve_band_indices(args.band_indices, args.bands_from_json, args.k)
    params_override = load_params_override(args.params_json, args.model)
    bands_df, classes_meta = load_metadata()
    wls = [float(bands_df.loc[b, "center_nm"]) for b in cols]
    native_fwhms = [float(bands_df.loc[b, "fwhm_nm"]) for b in cols]

    print(
        f"[Roihu Exp2 Eval] set={args.band_set_name!r} cols={cols} ({[round(w, 1) for w in wls]} nm) "
        f"model={args.model} seed={args.seed} train_size={args.train_size} n_jobs={n_jobs} "
        f"params_json={args.params_json}",
        flush=True,
    )

    X_train_full, y_train_full, X_val, y_val, X_test, y_test = load_pixel_cache()
    if args.train_size <= 0 or args.train_size >= len(y_train_full):
        X_tr_sel = X_train_full[:, cols]
        y_tr = y_train_full
    else:
        X_sub, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=args.seed)
        X_tr_sel = X_sub[:, cols]
        del X_sub
    X_val_sel = X_val[:, cols]
    X_test_sel = X_test[:, cols]
    del X_train_full, X_val, X_test

    t0 = time.time()
    if args.model == "lgbm":
        model = make_lgbm(seed=args.seed, n_jobs=n_jobs, params_override=params_override)
    else:
        model = make_rf(seed=args.seed, verbose=0, n_jobs=n_jobs, params_override=params_override)

    model.fit(X_tr_sel, y_tr)
    metrics = evaluate_model_extended(model, X_val_sel, y_val, X_test_sel, y_test, include_cm=args.save_cm)
    elapsed = round(time.time() - t0, 2)

    payload = {
        "experiment": "exp2_eval",
        "band_set": args.band_set_name,
        "model": args.model,
        "seed": args.seed,
        "train_size": int(len(y_tr)),
        "requested_train_size": int(args.train_size),
        "val_size": int(len(y_val)),
        "test_size": int(len(y_test)),
        "n_jobs": int(n_jobs),
        "k": len(cols),
        "band_source": band_source,
        "band_indices": cols,
        "wavelengths_nm": wls,
        "native_fwhm_nm": native_fwhms,
        "params_json": str(args.params_json) if args.params_json is not None else None,
        "params_override": params_override,
        "class_names": [c["name"] for c in classes_meta],
        "train_eval_sec": elapsed,
        **metrics,
    }

    save_json_atomic(payload, args.output_json)
    print(
        f"[Roihu Exp2 Eval Done] {args.band_set_name} | {args.model} seed={args.seed} | "
        f"Val F1={metrics['val_macro_f1']:.4f} | Test F1={metrics['test_macro_f1']:.4f} | "
        f"Test OA={metrics['test_oa']*100:.2f}% | {elapsed}s -> {args.output_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
