"""Verify the 15 official SpectralEarth EnMAP-EuroCrops classes and pixel counts per split."""

from collections import Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "enmap_eurocrops"
META_DIR = ROOT / "metadata"
RESULTS_DIR = ROOT / "results"

# Exact 15 foreground classes from AABNassim/spectral_earth configs/data/enmap_eurocrops.yaml
OFFICIAL_CODES = [
    3301090205,
    3301010600,
    3301090303,
    3301010800,
    3301090301,
    3303060000,
    3303030600,
    3303050000,
    3303030100,
    3301060500,
    3301060300,
    3303010000,
    3301020000,
    3301160000,
    3301029900,
]


def load_hcat_names(csv_path: Path) -> dict[int, tuple[str, str]]:
    df = pd.read_csv(csv_path)
    # Identify code and name columns
    code_col = [c for c in df.columns if "code" in c.lower()][0]
    name_cols = [c for c in df.columns if "name" in c.lower()]
    mapping = {}
    for _, row in df.iterrows():
        try:
            code = int(row[code_col])
        except (ValueError, TypeError):
            continue
        pretty = str(row[name_cols[0]]) if name_cols else str(code)
        machine = str(row[name_cols[1]]) if len(name_cols) > 1 else pretty
        mapping[code] = (pretty, machine)
    return mapping


def main() -> None:
    hcat = load_hcat_names(META_DIR / "HCAT2.csv")
    code_set = set(OFFICIAL_CODES)

    split_counts: dict[str, Counter[int]] = {}
    split_patches: dict[str, Counter[int]] = {}
    split_files: dict[str, int] = {}

    for split in ("train", "val", "test"):
        ids = (META_DIR / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        ids = [x.strip() for x in ids if x.strip()]
        split_files[split] = len(ids)
        px_counter: Counter[int] = Counter()
        patch_counter: Counter[int] = Counter()
        for rel_id in ids:
            mask_path = DATA_ROOT / "eurocrops" / rel_id
            with rasterio.open(mask_path) as src:
                mask = src.read(1)
            vals, cnts = np.unique(mask, return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                if v in code_set:
                    px_counter[v] += int(c)
                    patch_counter[v] += 1
        split_counts[split] = px_counter
        split_patches[split] = patch_counter

    print(f"Splits: train={split_files['train']}, val={split_files['val']}, test={split_files['test']} patches\n")
    print(f"{'Idx':>3} | {'HCAT Code':>10} | {'Crop Name':<32} | {'Train px':>10} | {'Val px':>9} | {'Test px':>9} | {'Total px':>10}")
    print("-" * 100)

    classes_meta = []
    totals = {"train": 0, "val": 0, "test": 0}
    for idx, code in enumerate(OFFICIAL_CODES):
        pretty, machine = hcat.get(code, (str(code), str(code)))
        tr = split_counts["train"][code]
        va = split_counts["val"][code]
        te = split_counts["test"][code]
        tot = tr + va + te
        totals["train"] += tr
        totals["val"] += va
        totals["test"] += te
        print(f"{idx:>3} | {code:>10} | {pretty:<32} | {tr:>10,} | {va:>9,} | {te:>9,} | {tot:>10,}")
        classes_meta.append(
            {
                "class_idx": idx,
                "hcat_code": code,
                "name": pretty,
                "machine_name": machine,
                "train_pixels": tr,
                "val_pixels": va,
                "test_pixels": te,
                "total_pixels": tot,
                "train_patches": split_patches["train"][code],
                "val_patches": split_patches["val"][code],
                "test_patches": split_patches["test"][code],
            }
        )

    print("-" * 100)
    grand = sum(totals.values())
    print(
        f"{'ALL':>3} | {'15 classes':>10} | {'':<32} | "
        f"{totals['train']:>10,} | {totals['val']:>9,} | {totals['test']:>9,} | {grand:>10,}"
    )

    out_meta = META_DIR / "eurocrops_15_classes.json"
    out_meta.write_text(json.dumps(classes_meta, indent=2), encoding="utf-8")
    print(f"\nSaved verified class table to {out_meta}")


if __name__ == "__main__":
    main()
