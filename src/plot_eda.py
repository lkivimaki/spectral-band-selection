"""Step 4b: Generate publication-ready EDA figures from cached data.

Requires running src/prepare_pixel_cache.py first.

Outputs (300 DPI PNGs in figures/):
1. eda_mean_spectra.png: Mean reflectance spectra (418-2446 nm) of all 15 crop classes.
2. eda_sample_patch.png: Side-by-side EnMAP RGB composite and 15-class EuroCrops mask.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "enmap_eurocrops"
META_DIR = ROOT / "metadata"
CACHE_DIR = ROOT / "data" / "pixel_cache"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

NODATA_VAL = -32768


def format_crop_name(machine_name: str) -> str:
    return machine_name.replace("_", " ").title()


def plot_mean_spectra(classes_meta: list[dict], bands_df: pd.DataFrame) -> Path:
    """Plot mean spectral reflectance curves (418-2446 nm) for all 15 crop classes."""
    train_data = np.load(CACHE_DIR / "train.npz")
    X_train = train_data["X"]
    y_train = train_data["y"]

    wavelengths = bands_df["center_nm"].to_numpy(dtype=np.float64)

    # Identify water-absorption gaps (> 30 nm jump between consecutive bands)
    gap_indices = np.where(np.diff(wavelengths) > 30.0)[0]

    # Insert NaNs at gap positions so matplotlib breaks lines cleanly across gaps
    wl_plot = np.insert(wavelengths, gap_indices + 1, np.nan)

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    cmap = plt.get_cmap("tab20")

    for c in classes_meta:
        idx = int(c["class_idx"])
        label = format_crop_name(c["name"])
        mask = y_train == idx
        if not mask.any():
            continue
        # Scale EnMAP L2A integer reflectance (typically 0-10000) to 0.0-1.0
        mean_spec = X_train[mask].mean(axis=0, dtype=np.float64) / 10000.0
        spec_plot = np.insert(mean_spec, gap_indices + 1, np.nan)
        ax.plot(wl_plot, spec_plot, label=label, color=cmap(idx % 20), linewidth=1.8, alpha=0.92)

    # Shade water-absorption gaps
    for gi in gap_indices:
        ax.axvspan(wavelengths[gi], wavelengths[gi + 1], color="lightgray", alpha=0.35, zorder=0)

    ax.set_xlabel("Center Wavelength (nm)", fontsize=12.5)
    ax.set_ylabel("Surface Reflectance (scaled / 10,000)", fontsize=12.5)
    ax.set_xlim(400, 2470)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        fontsize=9.8,
        frameon=True,
        columnspacing=1.0,
        handlelength=1.8,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "eda_mean_spectra.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def plot_sample_patch(
    sample_rel_id: str,
    classes_meta: list[dict],
    bands_df: pd.DataFrame,
) -> Path:
    """Plot side-by-side EnMAP RGB composite and 15-class EuroCrops mask."""
    wavelengths = bands_df["center_nm"].to_numpy(dtype=np.float64)
    r_idx = int(np.argmin(np.abs(wavelengths - 660.0)))
    g_idx = int(np.argmin(np.abs(wavelengths - 560.0)))
    b_idx = int(np.argmin(np.abs(wavelengths - 490.0)))

    with rasterio.open(DATA_ROOT / "enmap" / sample_rel_id) as src:
        cube = src.read()
    with rasterio.open(DATA_ROOT / "eurocrops" / sample_rel_id) as src:
        mask = src.read(1)

    rgb = np.stack([cube[r_idx], cube[g_idx], cube[b_idx]], axis=-1).astype(np.float32)
    rgb[rgb == NODATA_VAL] = np.nan
    for ch in range(3):
        valid_vals = rgb[:, :, ch][~np.isnan(rgb[:, :, ch])]
        p2, p98 = np.percentile(valid_vals, [2, 98])
        rgb[:, :, ch] = np.clip((rgb[:, :, ch] - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
    rgb = np.nan_to_num(rgb, nan=0.0)

    # Map mask to 0..14 (background = dark gray)
    code_to_idx = {int(c["hcat_code"]): int(c["class_idx"]) for c in classes_meta}
    idx_to_name = {int(c["class_idx"]): format_crop_name(c["name"]) for c in classes_meta}
    cmap = plt.get_cmap("tab20")

    mask_rgb = np.full((mask.shape[0], mask.shape[1], 3), 0.12, dtype=np.float32)
    present_classes: list[int] = []
    for hcat_code, c_idx in code_to_idx.items():
        locs = mask == hcat_code
        if locs.any():
            mask_rgb[locs] = cmap(c_idx % 20)[:3]
            present_classes.append(c_idx)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.2), gridspec_kw={"wspace": 0.08})
    axes[0].imshow(rgb)
    axes[0].set_title(
        f"EnMAP True-Color RGB\n({wavelengths[r_idx]:.0f} / {wavelengths[g_idx]:.0f} / {wavelengths[b_idx]:.0f} nm)",
        fontsize=12.5,
        pad=8,
    )
    axes[0].axis("off")

    axes[1].imshow(mask_rgb)
    axes[1].set_title(
        f"EuroCrops Ground-Truth Mask\n({len(present_classes)} of 15 target classes)",
        fontsize=12.5,
        pad=8,
    )
    axes[1].axis("off")

    legend_handles = [
        mpatches.Patch(color=(0.12, 0.12, 0.12), label="Background / Non-target")
    ] + [
        mpatches.Patch(color=cmap(c_idx % 20)[:3], label=idx_to_name[c_idx])
        for c_idx in sorted(present_classes)
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=3,
        fontsize=10.2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.06),
        columnspacing=1.0,
    )

    out_path = FIGURES_DIR / "eda_sample_patch.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def main() -> None:
    print("=== Step 4b: Generating EDA Figures ===")
    report_path = RESULTS_DIR / "data_sanity_check.json"
    if not report_path.exists() or not (CACHE_DIR / "train.npz").exists():
        raise FileNotFoundError(
            "Pixel cache or sanity-check report not found. Run src/prepare_pixel_cache.py first."
        )

    summary = json.loads(report_path.read_text(encoding="utf-8"))
    classes_meta = json.loads((META_DIR / "eurocrops_15_classes.json").read_text(encoding="utf-8"))
    bands_df = pd.read_csv(META_DIR / "enmap_bands_remapped.csv")

    spec_fig = plot_mean_spectra(classes_meta, bands_df)
    print(f"  Saved: {spec_fig}")

    patch_fig = plot_sample_patch(summary["best_sample_train_patch"], classes_meta, bands_df)
    print(f"  Saved: {patch_fig}")
    print("\nDone! EDA figures ready.")


if __name__ == "__main__":
    main()
