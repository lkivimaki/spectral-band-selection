"""Step 4a: Data check and fast pixel cache builder.

What this script does:
1. Verifies zero patch overlap across the official train/val/test splits.
2. Scans all 1,800 EnMAP-EuroCrops patches, extracts foreground crop pixels
   belonging to the 15 official classes, checks for -32768 (nodata) values,
   and filters out any invalid pixels.
3. Saves fast uncompressed NumPy caches to data/pixel_cache/{train,val,test}.npz
   with X (int16), y (uint8), patch_id (int32), and patch_names.
4. Saves a full check report to results/data_sanity_check.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "enmap_eurocrops"
META_DIR = ROOT / "metadata"
CACHE_DIR = ROOT / "data" / "pixel_cache"
RESULTS_DIR = ROOT / "results"

NODATA_VAL = -32768


def load_splits() -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        lines = (META_DIR / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        splits[split] = [line.strip() for line in lines if line.strip()]
    return splits


def check_split_overlap(splits: dict[str, list[str]]) -> dict[str, int]:
    sets = {k: set(v) for k, v in splits.items()}
    overlaps = {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }
    if any(v > 0 for v in overlaps.values()):
        raise RuntimeError(f"Data leakage detected! Split overlaps: {overlaps}")
    return overlaps


def build_pixel_cache(
    splits: dict[str, list[str]],
    classes_meta: list[dict],
) -> dict:
    """Extract valid crop pixels per split, save .npz caches, and find best sample patch."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    code_to_idx = {int(c["hcat_code"]): int(c["class_idx"]) for c in classes_meta}
    official_codes = np.array(list(code_to_idx.keys()), dtype=np.uint32)

    summary: dict = {"splits": {}, "global_min": None, "global_max": None}
    best_sample_patch = ""
    best_sample_score = (-1, -1)  # (num_unique_classes, valid_crop_pixels)

    global_min = np.iinfo(np.int16).max
    global_max = np.iinfo(np.int16).min

    for split in ("train", "val", "test"):
        rel_ids = splits[split]
        x_chunks: list[np.ndarray] = []
        y_chunks: list[np.ndarray] = []
        pid_chunks: list[np.ndarray] = []

        total_fg_pixels = 0
        nodata_fg_pixels = 0
        patches_with_crops = 0

        for patch_idx, rel_id in enumerate(tqdm(rel_ids, desc=f"Extracting {split}", unit="patch")):
            mask_path = DATA_ROOT / "eurocrops" / rel_id
            img_path = DATA_ROOT / "enmap" / rel_id

            with rasterio.open(mask_path) as m_src:
                mask = m_src.read(1)  # (128, 128), uint32

            fg_mask = np.isin(mask, official_codes)
            fg_count = int(fg_mask.sum())
            if fg_count == 0:
                continue

            patches_with_crops += 1
            total_fg_pixels += fg_count

            with rasterio.open(img_path) as i_src:
                cube = i_src.read()  # (202, 128, 128), int16

            # Extract foreground pixels -> shape (fg_count, 202)
            pixels = cube[:, fg_mask].T
            raw_labels = mask[fg_mask]

            # Check for -32768 nodata in any of the 202 spectral bands
            has_nodata = (pixels == NODATA_VAL).any(axis=1)
            n_bad = int(has_nodata.sum())
            nodata_fg_pixels += n_bad

            if n_bad > 0:
                valid = ~has_nodata
                pixels = pixels[valid]
                raw_labels = raw_labels[valid]

            if pixels.shape[0] == 0:
                continue

            # Map 10-digit HCAT codes to compact 0..14 class indices
            y_patch = np.fromiter(
                (code_to_idx[int(code)] for code in raw_labels),
                dtype=np.uint8,
                count=len(raw_labels),
            )
            pid_patch = np.full(len(raw_labels), patch_idx, dtype=np.int32)

            p_min = int(pixels.min())
            p_max = int(pixels.max())
            if p_min < global_min:
                global_min = p_min
            if p_max > global_max:
                global_max = p_max

            x_chunks.append(pixels.astype(np.int16, copy=False))
            y_chunks.append(y_patch)
            pid_chunks.append(pid_patch)

            # Track a visually rich training patch for the EDA RGB + mask figure
            if split == "train":
                n_classes = int(np.unique(y_patch).size)
                score = (n_classes, int(pixels.shape[0]))
                if score > best_sample_score:
                    best_sample_score = score
                    best_sample_patch = rel_id

        X = np.concatenate(x_chunks, axis=0)
        y = np.concatenate(y_chunks, axis=0)
        patch_id = np.concatenate(pid_chunks, axis=0)

        cache_path = CACHE_DIR / f"{split}.npz"
        np.savez(
            cache_path,
            X=X,
            y=y,
            patch_id=patch_id,
            patch_names=np.array(rel_ids, dtype=str),
        )

        summary["splits"][split] = {
            "total_patches": len(rel_ids),
            "patches_with_crops": patches_with_crops,
            "total_foreground_pixels": total_fg_pixels,
            "nodata_foreground_pixels": nodata_fg_pixels,
            "valid_pixels": int(X.shape[0]),
            "cache_file": str(cache_path.relative_to(ROOT)),
        }

    summary["global_min"] = int(global_min)
    summary["global_max"] = int(global_max)
    summary["best_sample_train_patch"] = best_sample_patch
    summary["best_sample_patch_classes"] = best_sample_score[0]
    summary["best_sample_patch_pixels"] = best_sample_score[1]
    return summary


def main() -> None:
    print("=== Step 4a: Data Sanity Check & Pixel Cache ===")
    splits = load_splits()
    overlaps = check_split_overlap(splits)
    print(f"Split overlap check PASSED: {overlaps}")

    classes_meta = json.loads((META_DIR / "eurocrops_15_classes.json").read_text(encoding="utf-8"))
    summary = build_pixel_cache(splits, classes_meta)
    summary["split_overlaps"] = overlaps

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / "data_sanity_check.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved sanity check report to {report_path}")

    for split, stats in summary["splits"].items():
        print(
            f"  {split:>5}: {stats['valid_pixels']:>10,} valid px "
            f"({stats['nodata_foreground_pixels']:,} nodata removed) -> {stats['cache_file']}"
        )
    print(f"  Global valid reflectance range: [{summary['global_min']}, {summary['global_max']}]")
    print("\nDone! Pixel cache ready. Next: run src/plot_eda.py")


if __name__ == "__main__":
    main()
