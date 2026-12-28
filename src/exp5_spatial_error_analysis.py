r"""Experiment 5 (Section 5.3): Spatial Error Analysis — Border vs. Interior Accuracy & Error Maps.

Supports two execution modes:
  1. Fast Roihu-predictions mode (RECOMMENDED — ~5 seconds locally, includes 202-Band RF!):
     `python src\exp5_spatial_error_analysis.py --preds-dir results\roihu\exp5`
     Loads full-3.63M seed=42 test predictions (`pred_<tag>_seed42.npy.gz`) exported on Roihu,
     verifies bit-for-bit pixel alignment against `data/pixel_cache/test.npz["y"]`, maps predictions
     back onto all 360 raw 128x128 test GeoTIFFs, computes overall + per-class border vs. interior
     accuracy for all 4 models (202/3-band LGBM & 202/3-band RF), and renders 300-DPI error maps.
  2. Standalone local training mode (fallback if not using Roihu predictions):
     `python src\exp5_spatial_error_analysis.py [--train-size 300000]`
  3. Instant re-plotting mode:
     `python src\exp5_spatial_error_analysis.py --plot-only`
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import binary_erosion
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from roihu_utils import (
    CACHE_DIR,
    DATA_ROOT,
    FIGURES_DIR,
    META_DIR,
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
    stratified_subsample,
)


BEAM_VNIR_JSON = RESULTS_DIR / "roihu" / "exp2" / "beam_vnir_only_k20_seed42.json"
LGBM_K3_PARAMS = RESULTS_DIR / "roihu" / "tune_k3" / "lgbm_k3_vnir_tuned.json"
RF_K3_PARAMS = RESULTS_DIR / "roihu" / "tune_k3" / "rf_k3_vnir_tuned.json"

JSON_PATH = RESULTS_DIR / "exp5_spatial_error.json"
PLOT_CACHE_PATH = RESULTS_DIR / "exp5_chosen_patch_maps.npz"
FIG_LGBM_PATH = FIGURES_DIR / "exp5_spatial_error_maps.png"
FIG_RF_PATH = FIGURES_DIR / "exp5_spatial_error_maps_rf.png"
NODATA = -32768


def load_npy_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        return np.load(fh)


def build_rgb(img: np.ndarray, bands_df) -> np.ndarray:
    """Create zero-anchored true-color RGB (/ 99th percentile + gamma) from 660/561/492 nm."""
    wls = bands_df["center_nm"].to_numpy()
    idx = [int(np.argmin(np.abs(wls - t))) for t in (660.0, 560.0, 490.0)]
    rgb = np.stack([img[i].astype(np.float32) for i in idx], axis=-1)
    rgb[rgb == NODATA] = np.nan
    valid = rgb[~np.isnan(rgb)]
    if len(valid) == 0:
        return np.zeros_like(rgb)
    hi = float(np.percentile(valid, 99))
    out = np.clip(np.maximum(np.nan_to_num(rgb, nan=0.0), 0.0) / max(hi, 1e-6), 0.0, 1.0)
    return np.power(out, 1.0 / 1.8)


def compute_interior_mask(label_map: np.ndarray) -> np.ndarray:
    """True for labeled pixels whose 4-connected neighbors all share the exact same class."""
    interior = np.zeros_like(label_map, dtype=bool)
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    for cls in np.unique(label_map):
        if cls < 0:
            continue
        cls_mask = label_map == cls
        interior |= binary_erosion(cls_mask, structure=struct, border_value=0)
    return interior


def plot_error_maps(
    chosen: list[dict],
    rgbs: list[np.ndarray],
    gts: list[np.ndarray],
    err_202s: list[np.ndarray],
    err_3s: list[np.ndarray],
    b3_wls: list[float],
    model_label: str,
    acc_202_key: str,
    acc_3_key: str,
    out_path: Path,
) -> None:
    """Render 3x4 300-DPI A4-readable spatial error map figure."""
    fig, axes = plt.subplots(3, 4, figsize=(9.4, 7.5), dpi=300)
    gt_cmap = plt.get_cmap("tab20", 15)
    err_cmap = ListedColormap(["#d9d9d9", "#d62728", "#2ca02c"])  # 0=bg, 1=error, 2=correct

    col_titles = [
        "EnMAP True-Color RGB",
        "Ground Truth (15 Crops)",
        f"202-Band {model_label}",
        f"3-Band VNIR {model_label}\n({b3_wls[0]:.0f}/{b3_wls[1]:.0f}/{b3_wls[2]:.0f} nm)",
    ]

    for row, rec in enumerate(chosen):
        gt_masked = np.ma.masked_where(gts[row] < 0, gts[row])

        axes[row, 0].imshow(rgbs[row])
        axes[row, 0].set_ylabel(f"Patch {rec['rel'].replace('.tif', '')}\n({rec['n_classes']} crops)", fontsize=8.5)

        axes[row, 1].set_facecolor("#d9d9d9")
        axes[row, 1].imshow(gt_masked, cmap=gt_cmap, vmin=0, vmax=14, interpolation="nearest")

        axes[row, 2].imshow(err_202s[row], cmap=err_cmap, vmin=0, vmax=2, interpolation="nearest")
        axes[row, 2].set_xlabel(f"OA: {rec[acc_202_key]*100:.1f}%", fontsize=8.5)

        axes[row, 3].imshow(err_3s[row], cmap=err_cmap, vmin=0, vmax=2, interpolation="nearest")
        axes[row, 3].set_xlabel(f"OA: {rec[acc_3_key]*100:.1f}%", fontsize=8.5)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=9.2, fontweight="bold")

    legend_handles = [
        Patch(facecolor="#2ca02c", label="Correct prediction"),
        Patch(facecolor="#d62728", label="Misclassified pixel"),
        Patch(facecolor="#d9d9d9", edgecolor="#888888", label="Background / Non-target"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=9.0)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: Spatial Error Analysis on all 360 test GeoTIFFs.")
    parser.add_argument(
        "--preds-dir",
        type=Path,
        default=None,
        help="Directory with Roihu-exported pred_<tag>_seed42.npy.gz files (skips local training; ~5s).",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=0,
        help="Local training pixels if --preds-dir is not provided (0 = full 3.63M).",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from cached patch maps.")
    args = parser.parse_args()

    if args.plot_only:
        meta = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        npz = np.load(PLOT_CACHE_PATH)
        wls = meta["selected_3band_wavelengths_nm"]
        plot_error_maps(
            meta["plotted_patches"],
            [npz[f"rgb_{i}"] for i in range(3)],
            [npz[f"gt_{i}"] for i in range(3)],
            [npz[f"err_202_band_lgbm_{i}"] for i in range(3)],
            [npz[f"err_3_band_lgbm_{i}"] for i in range(3)],
            wls, "LightGBM", "acc_202_band_lgbm", "acc_3_band_lgbm", FIG_LGBM_PATH,
        )
        if "err_202_band_rf_0" in npz.files:
            plot_error_maps(
                meta["plotted_patches"],
                [npz[f"rgb_{i}"] for i in range(3)],
                [npz[f"gt_{i}"] for i in range(3)],
                [npz[f"err_202_band_rf_{i}"] for i in range(3)],
                [npz[f"err_3_band_rf_{i}"] for i in range(3)],
                wls, "Random Forest", "acc_202_band_rf", "acc_3_band_rf", FIG_RF_PATH,
            )
        print(f"Regenerated figures from {PLOT_CACHE_PATH}")
        return

    t0 = time.time()
    bands_df, classes_meta = load_metadata()
    class_names = [c["name"] for c in classes_meta]
    hcat_to_idx = {int(c["hcat_code"]): int(c["class_idx"]) for c in classes_meta}
    b3_idx, b3_source = resolve_band_indices(None, BEAM_VNIR_JSON, 3)
    b3_wls = [float(bands_df.loc[b, "center_nm"]) for b in b3_idx]

    precomputed_preds: dict[str, np.ndarray] | None = None
    models: dict = {}
    train_count = 3_631_080

    if args.preds_dir is not None:
        precomputed_preds = {}
        for tag in ("202_band_lgbm", "3_band_lgbm", "202_band_rf", "3_band_rf"):
            pfile = args.preds_dir / f"pred_{tag}_seed{args.seed}.npy.gz"
            if pfile.exists():
                precomputed_preds[tag] = load_npy_gz(pfile)
                print(f"Loaded {pfile} ({len(precomputed_preds[tag]):,} px)", flush=True)
        if not precomputed_preds:
            raise FileNotFoundError(f"No pred_*_seed{args.seed}.npy.gz files found in {args.preds_dir}")
        model_keys = tuple(precomputed_preds.keys())
        y_test_npz = np.load(CACHE_DIR / "test.npz")["y"]
    else:
        n_jobs = get_n_jobs(args.n_jobs)
        lgbm_k3_override = load_params_override(LGBM_K3_PARAMS, "lgbm")
        rf_k3_override = load_params_override(RF_K3_PARAMS, "rf")
        X_train_full, y_train_full, X_val, y_val, _, _ = load_pixel_cache()
        if args.train_size <= 0 or args.train_size >= len(y_train_full):
            X_tr, y_tr = X_train_full, y_train_full
        else:
            X_tr, y_tr = stratified_subsample(X_train_full, y_train_full, n_samples=args.train_size, seed=args.seed)
            del X_train_full, y_train_full
        train_count = int(len(y_tr))
        X_tr_3 = X_tr[:, b3_idx]
        X_val_10k, y_val_10k = X_val[:10_000], y_val[:10_000]
        del X_val, y_val
        gc.collect()

        print(f"[1/3] Training 202-Band LGBM ({train_count:,} px)...", flush=True)
        lgb_202 = make_lgbm(seed=args.seed, n_jobs=n_jobs)
        lgb_202.fit(X_tr, y_tr, eval_set=[(X_val_10k, y_val_10k)], callbacks=[lgb.log_evaluation(period=50)])
        del X_tr, X_val_10k, y_val_10k
        if "X_train_full" in locals():
            del X_train_full
        gc.collect()

        print(f"[2/3] Training 3-Band LGBM ({train_count:,} px)...", flush=True)
        lgb_3 = make_lgbm(seed=args.seed, n_jobs=n_jobs, params_override=lgbm_k3_override)
        lgb_3.fit(X_tr_3, y_tr)

        print(f"[3/3] Training 3-Band RF ({train_count:,} px)...", flush=True)
        rf_3 = make_rf(seed=args.seed, verbose=0, n_jobs=n_jobs, params_override=rf_k3_override)
        rf_3.fit(X_tr_3, y_tr)
        del X_tr_3, y_tr
        gc.collect()

        models = {"202_band_lgbm": lgb_202, "3_band_lgbm": lgb_3, "3_band_rf": rf_3}
        model_keys = tuple(models.keys())
        y_test_npz = None

    test_files = [
        line.strip()
        for line in (META_DIR / "splits" / "test.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"\nMapping spatial errors across {len(test_files)} test GeoTIFF patches...", flush=True)

    stats = {
        m: {
            "border_correct": 0,
            "border_total": 0,
            "interior_correct": 0,
            "interior_total": 0,
            "per_class_border_correct": [0] * 15,
            "per_class_border_total": [0] * 15,
            "per_class_interior_correct": [0] * 15,
            "per_class_interior_total": [0] * 15,
        }
        for m in model_keys
    }
    all_y_true: list[np.ndarray] = []
    all_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_keys}
    patch_records: list[dict] = []
    patch_slices: dict[str, tuple[int, int]] = {}
    offset = 0

    for rel in tqdm(test_files, desc="Test patches", unit="patch"):
        with rasterio.open(DATA_ROOT / "enmap" / rel) as src:
            img = src.read()  # (202, H, W)
        with rasterio.open(DATA_ROOT / "eurocrops" / rel) as src:
            raw_mask = src.read(1)  # (H, W)

        H, W = raw_mask.shape
        label_map = np.full((H, W), -1, dtype=np.int16)
        for hcat, cls_idx in hcat_to_idx.items():
            label_map[raw_mask == hcat] = cls_idx

        valid_mask = (label_map >= 0) & (~np.any(img == NODATA, axis=0))
        n_valid = int(valid_mask.sum())
        if n_valid == 0:
            continue

        interior_mask = compute_interior_mask(label_map) & valid_mask
        border_mask = valid_mask & (~interior_mask)
        y_true = label_map[valid_mask].astype(np.uint8)
        is_int = interior_mask[valid_mask]
        is_brd = border_mask[valid_mask]

        if precomputed_preds is not None:
            preds = {k: arr[offset : offset + n_valid] for k, arr in precomputed_preds.items()}
            patch_slices[rel] = (offset, offset + n_valid)
            offset += n_valid
        else:
            X_pix = img[:, valid_mask].T
            X_pix_3 = X_pix[:, b3_idx]
            preds = {
                "202_band_lgbm": models["202_band_lgbm"].predict(X_pix).astype(np.uint8),
                "3_band_lgbm": models["3_band_lgbm"].predict(X_pix_3).astype(np.uint8),
                "3_band_rf": models["3_band_rf"].predict(X_pix_3).astype(np.uint8),
            }

        all_y_true.append(y_true)
        rec = {
            "rel": rel,
            "n_valid": n_valid,
            "n_border": int(is_brd.sum()),
            "n_interior": int(is_int.sum()),
            "n_classes": int(len(np.unique(y_true))),
        }
        for key, pred in preds.items():
            all_preds[key].append(pred)
            corr = pred == y_true
            rec[f"acc_{key}"] = float(corr.mean())
            s = stats[key]
            s["border_correct"] += int(corr[is_brd].sum())
            s["border_total"] += int(is_brd.sum())
            s["interior_correct"] += int(corr[is_int].sum())
            s["interior_total"] += int(is_int.sum())
            for cls in np.unique(y_true):
                c = int(cls)
                c_brd = is_brd & (y_true == c)
                c_int = is_int & (y_true == c)
                s["per_class_border_correct"][c] += int(corr[c_brd].sum())
                s["per_class_border_total"][c] += int(c_brd.sum())
                s["per_class_interior_correct"][c] += int(corr[c_int].sum())
                s["per_class_interior_total"][c] += int(c_int.sum())
        patch_records.append(rec)

    y_true_all = np.concatenate(all_y_true)
    if y_test_npz is not None:
        assert len(y_true_all) == len(y_test_npz), f"Length mismatch: {len(y_true_all)} vs {len(y_test_npz)}"
        assert np.array_equal(y_true_all, y_test_npz), "Pixel-order alignment mismatch against test.npz['y']!"
        print(f"Verified 100% bit-for-bit alignment across all {len(y_true_all):,} test pixels!", flush=True)

    summary: dict = {}
    print("\n=== SPATIAL ERROR SUMMARY (ALL 360 TEST PATCHES) ===", flush=True)
    for key in model_keys:
        s = stats[key]
        pred_all = np.concatenate(all_preds[key])
        test_f1 = float(f1_score(y_true_all, pred_all, average="macro"))
        test_oa = float(accuracy_score(y_true_all, pred_all))
        b_acc = s["border_correct"] / max(s["border_total"], 1)
        i_acc = s["interior_correct"] / max(s["interior_total"], 1)

        per_class = []
        for c, cname in enumerate(class_names):
            bt = s["per_class_border_total"][c]
            it = s["per_class_interior_total"][c]
            ba = s["per_class_border_correct"][c] / max(bt, 1)
            ia = s["per_class_interior_correct"][c] / max(it, 1)
            per_class.append({
                "class_idx": c,
                "class_name": cname,
                "border_total": bt,
                "interior_total": it,
                "border_share_pct": round(bt / max(bt + it, 1) * 100.0, 2),
                "border_accuracy": round(ba, 4),
                "interior_accuracy": round(ia, 4),
                "interior_minus_border_pp": round((ia - ba) * 100.0, 2),
            })

        summary[key] = {
            "test_macro_f1": round(test_f1, 4),
            "test_oa": round(test_oa, 4),
            "border_correct": s["border_correct"],
            "border_total": s["border_total"],
            "interior_correct": s["interior_correct"],
            "interior_total": s["interior_total"],
            "border_share_pct": round(s["border_total"] / max(s["border_total"] + s["interior_total"], 1) * 100.0, 2),
            "border_accuracy": round(b_acc, 4),
            "interior_accuracy": round(i_acc, 4),
            "interior_minus_border_pp": round((i_acc - b_acc) * 100.0, 2),
            "per_class": per_class,
        }
        print(
            f"  {key:14s} | Test F1={test_f1:.4f} OA={test_oa*100:5.2f}% | "
            f"Interior={i_acc*100:5.2f}% ({s['interior_total']:,} px) | "
            f"Border={b_acc*100:5.2f}% ({s['border_total']:,} px) | "
            f"Gap=+{(i_acc - b_acc)*100:.2f} pp",
            flush=True,
        )

    # Pick 3 visually rich test patches spanning low, median, and high accuracy
    sort_key = "acc_202_band_lgbm" if "202_band_lgbm" in model_keys else f"acc_{model_keys[0]}"
    rich = [p for p in patch_records if p["n_valid"] >= 5000 and p["n_classes"] >= 4]
    rich.sort(key=lambda p: p[sort_key])
    chosen = [rich[len(rich) // 6], rich[len(rich) // 2], rich[5 * len(rich) // 6]]

    rgbs, gts = [], []
    err_maps: dict[str, list[np.ndarray]] = {m: [] for m in model_keys}
    npz_payload = {}

    for i, rec in enumerate(chosen):
        rel = rec["rel"]
        with rasterio.open(DATA_ROOT / "enmap" / rel) as src:
            img = src.read()
        with rasterio.open(DATA_ROOT / "eurocrops" / rel) as src:
            raw_mask = src.read(1)

        H, W = raw_mask.shape
        label_map = np.full((H, W), -1, dtype=np.int16)
        for hcat, cls_idx in hcat_to_idx.items():
            label_map[raw_mask == hcat] = cls_idx
        valid_mask = (label_map >= 0) & (~np.any(img == NODATA, axis=0))
        y_true = label_map[valid_mask].astype(np.uint8)

        rgb = build_rgb(img, bands_df)
        rgbs.append(rgb)
        gts.append(label_map)
        npz_payload[f"rgb_{i}"] = rgb
        npz_payload[f"gt_{i}"] = label_map

        if precomputed_preds is not None:
            lo, hi = patch_slices[rel]
            p_dict = {k: arr[lo:hi] for k, arr in precomputed_preds.items()}
        else:
            X_pix = img[:, valid_mask].T
            p_dict = {
                "202_band_lgbm": models["202_band_lgbm"].predict(X_pix).astype(np.uint8),
                "3_band_lgbm": models["3_band_lgbm"].predict(X_pix[:, b3_idx]).astype(np.uint8),
                "3_band_rf": models["3_band_rf"].predict(X_pix[:, b3_idx]).astype(np.uint8),
            }

        for k, pred in p_dict.items():
            emap = np.zeros((H, W), dtype=np.int8)
            emap[valid_mask] = np.where(pred == y_true, 2, 1)
            err_maps[k].append(emap)
            npz_payload[f"err_{k}_{i}"] = emap

    np.savez(PLOT_CACHE_PATH, **npz_payload)
    if "202_band_lgbm" in err_maps and "3_band_lgbm" in err_maps:
        plot_error_maps(
            chosen, rgbs, gts, err_maps["202_band_lgbm"], err_maps["3_band_lgbm"],
            b3_wls, "LightGBM", "acc_202_band_lgbm", "acc_3_band_lgbm", FIG_LGBM_PATH,
        )
    if "202_band_rf" in err_maps and "3_band_rf" in err_maps:
        plot_error_maps(
            chosen, rgbs, gts, err_maps["202_band_rf"], err_maps["3_band_rf"],
            b3_wls, "Random Forest", "acc_202_band_rf", "acc_3_band_rf", FIG_RF_PATH,
        )

    out = {
        "experiment": "exp5_spatial_error_analysis",
        "mode": "roihu_preds" if precomputed_preds is not None else "local_train",
        "preds_dir": str(args.preds_dir) if args.preds_dir is not None else None,
        "train_size": train_count,
        "seed": int(args.seed),
        "selected_3band_source": b3_source,
        "selected_3band_indices": b3_idx,
        "selected_3band_wavelengths_nm": b3_wls,
        "models_evaluated": list(model_keys),
        "total_test_patches": len(test_files),
        "total_valid_test_pixels": int(len(y_true_all)),
        "runtime_sec": round(time.time() - t0, 1),
        "border_vs_interior": summary,
        "plotted_patches": chosen,
    }
    save_json_atomic(out, JSON_PATH)
    print(f"\nSaved {JSON_PATH}, {PLOT_CACHE_PATH}, and error map figure(s) in {out['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
