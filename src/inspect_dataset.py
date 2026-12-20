"""Inspect the extracted EnMAP-EuroCrops dataset structure, metadata, and class distribution."""

from collections import Counter
from pathlib import Path
import json
import numpy as np
import rasterio
from tqdm import tqdm


DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "enmap_eurocrops"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_ROOT}")

    print(f"=== Dataset Root: {DATA_ROOT} ===")
    top_entries = sorted(DATA_ROOT.iterdir())
    for entry in top_entries:
        kind = "DIR " if entry.is_dir() else "FILE"
        size = "" if entry.is_dir() else f" ({entry.stat().st_size:,} bytes)"
        print(f"  [{kind}] {entry.name}{size}")

    # Find all files by top-level subfolder
    print("\n=== File counts by subfolder ===")
    for entry in top_entries:
        if entry.is_dir():
            files = [p for p in entry.rglob("*") if p.is_file()]
            exts = Counter(p.suffix.lower() for p in files)
            print(f"  {entry.name}: {len(files)} files, extensions={dict(exts)}")
            if files:
                print(f"    sample: {files[0].relative_to(DATA_ROOT)}")

    # Print any small text/csv/json files at top level
    print("\n=== Top-level metadata / split files ===")
    for entry in top_entries:
        if entry.is_file() and entry.stat().st_size < 5_000_000:
            lines = entry.read_text(encoding="utf-8", errors="replace").splitlines()
            print(f"  {entry.name}: {len(lines)} lines")
            for line in lines[:5]:
                print(f"    {line}")

    # Inspect sample EnMAP hyperspectral image
    enmap_dir = DATA_ROOT / "enmap"
    enmap_tifs = sorted(enmap_dir.rglob("*.tif")) if enmap_dir.exists() else []
    print(f"\n=== EnMAP GeoTIFFs found: {len(enmap_tifs)} ===")
    enmap_info = {}
    if enmap_tifs:
        sample_img = enmap_tifs[0]
        with rasterio.open(sample_img) as src:
            arr = src.read()
            enmap_info = {
                "sample_file": str(sample_img.relative_to(DATA_ROOT)),
                "count_bands": src.count,
                "height": src.height,
                "width": src.width,
                "dtypes": list(set(src.dtypes)),
                "nodata": src.nodata,
                "crs": str(src.crs),
                "min": float(np.nanmin(arr)),
                "max": float(np.nanmax(arr)),
                "mean": float(np.nanmean(arr)),
                "tags": src.tags(),
                "band_1_tags": src.tags(1),
                "descriptions_first_5": list(src.descriptions[:5]),
            }
            print(json.dumps(enmap_info, indent=2, default=str))

    # Locate label GeoTIFFs (any other folder with .tif files)
    label_dirs = [d for d in top_entries if d.is_dir() and d.name != "enmap"]
    label_summary = {}
    for ldir in label_dirs:
        ltifs = sorted(ldir.rglob("*.tif"))
        if not ltifs:
            continue
        print(f"\n=== Scanning {len(ltifs)} label GeoTIFFs in '{ldir.name}' ===")
        pixel_counts: Counter[int] = Counter()
        patch_presence: Counter[int] = Counter()
        shapes = Counter()
        dtypes = Counter()
        for p in tqdm(ltifs, desc=f"Scanning {ldir.name}"):
            with rasterio.open(p) as src:
                mask = src.read(1)
                shapes[mask.shape] += 1
                dtypes[str(mask.dtype)] += 1
                vals, cnts = np.unique(mask, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    pixel_counts[int(v)] += int(c)
                    patch_presence[int(v)] += 1

        total_pixels = sum(pixel_counts.values())
        print(f"  Shapes: {dict(shapes)}, Dtypes: {dict(dtypes)}")
        print(f"  Total pixels: {total_pixels:,}")
        print(f"  {'Class ID':>8} | {'Pixels':>12} | {'Share %':>8} | {'Patches':>8}")
        print("  " + "-" * 46)
        for cls_id in sorted(pixel_counts):
            cnt = pixel_counts[cls_id]
            pct = 100.0 * cnt / total_pixels if total_pixels else 0.0
            print(f"  {cls_id:>8} | {cnt:>12,} | {pct:>7.2f}% | {patch_presence[cls_id]:>8}")

        label_summary[ldir.name] = {
            "num_files": len(ltifs),
            "shapes": {str(k): v for k, v in shapes.items()},
            "dtypes": dict(dtypes),
            "total_pixels": total_pixels,
            "pixel_counts": {str(k): pixel_counts[k] for k in sorted(pixel_counts)},
            "patch_presence": {str(k): patch_presence[k] for k in sorted(patch_presence)},
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "dataset_inspection.json"
    out_path.write_text(
        json.dumps(
            {
                "num_enmap_tifs": len(enmap_tifs),
                "enmap_sample": enmap_info,
                "labels": label_summary,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved inspection summary to {out_path}")


if __name__ == "__main__":
    main()
