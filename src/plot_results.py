r"""Generate all thesis experiment figures (300 DPI) from saved JSON results.

Reads saved outputs in results/ without retraining any models (~2 seconds):
  1. figures/exp1_band_reduction_curve.png  (RQ1)
  2. figures/exp2_3band_comparison.png      (RQ2 & RQ3)
  3. figures/exp3_per_crop_f1.png           (RQ3 per-crop drop)
  4. figures/exp3_confusion_matrix.png      (RQ3 15x15 confusion matrix, if saved)
  5. figures/exp4_fwhm_curve.png            (RQ4)
  6. figures/exp4_filter_responses.png      (RQ4 filter curves)

Usage (inside activated .venv):
  python src\plot_results.py
"""

from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from utils import FIGURES_DIR, RESULTS_DIR


FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def plot_exp1(exp1: dict) -> None:
    df = pd.DataFrame(exp1["runs"].values())
    k_list = exp1["config"]["k_list"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))

    for model_name, color, marker in [
        ("LightGBM (300k)", "#1f77b4", "o"),
        ("Random Forest (300k)", "#ff7f0e", "s"),
    ]:
        sub = df[df["model"] == model_name].sort_values("k")
        axes[0].plot(sub["k"], sub["test_macro_f1"], marker=marker, color=color, linewidth=2.2, label=model_name)
        axes[1].plot(sub["k"], sub["test_oa"], marker=marker, color=color, linewidth=2.2, label=model_name)

    full = exp1.get("full_data_lgbm_202")
    if full:
        axes[0].scatter([202], [full["test_macro_f1"]], color="#1f77b4", marker="*", s=200, zorder=5, label="LightGBM (Full 3.63M)")
        axes[1].scatter([202], [full["test_oa"]], color="#1f77b4", marker="*", s=200, zorder=5, label="LightGBM (Full 3.63M)")

    for ax, ylabel, title in [
        (axes[0], "Test Macro F1", "Test Macro F1 vs. Number of Bands"),
        (axes[1], "Test Overall Accuracy", "Test Overall Accuracy vs. Number of Bands"),
    ]:
        ax.set_xscale("log")
        ax.set_xticks(k_list)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.invert_xaxis()
        ax.set_xlabel("Number of Spectral Bands (k, log scale)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=12.5)
        ax.tick_params(axis="both", labelsize=10.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=10.2)

    fig.tight_layout()
    out = FIGURES_DIR / "exp1_band_reduction_curve.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_exp2_and_exp3(exp1: dict, exp2: dict) -> None:
    evals = exp2["evaluations"]
    order = [
        "All 202 Bands (Baseline)",
        "Optimal 3-Band (VNIR+SWIR)",
        "Optimal 3-Band (VNIR-only)",
        "Standard Green-Red-NIR",
        "Standard RGB",
        "Naive Top-3 Gain (Exp 1)",
    ]
    lgb_f1 = [exp1["runs"]["LightGBM (300k)__k202"]["test_macro_f1"]] + [
        evals[f"{b}__LightGBM (300k)"]["test_macro_f1"] for b in order[1:]
    ]
    rf_f1 = [exp1["runs"]["Random Forest (300k)__k202"]["test_macro_f1"]] + [
        evals[f"{b}__Random Forest (300k)"]["test_macro_f1"] for b in order[1:]
    ]

    # --- Exp 2: 3-Band Comparison Bar Chart ---
    x = np.arange(len(order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    b1 = ax.bar(x - w / 2, lgb_f1, w, label="LightGBM (300k)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, rf_f1, w, label="Random Forest (300k)", color="#ff7f0e")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.009, f"{h:.3f}", ha="center", va="bottom", fontsize=10.0)

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=18, ha="right", fontsize=10.5)
    ax.set_ylabel("Test Macro F1", fontsize=12)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylim(0, max(max(lgb_f1), max(rf_f1)) + 0.09)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=11)
    fig.tight_layout()
    out1 = FIGURES_DIR / "exp2_3band_comparison.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out1}")

    # --- Exp 3: Per-Crop F1 Comparison ---
    names = [c.replace("_", " ").title() for c in exp2["config"]["class_names"]]
    f1_202 = np.array(exp1["runs"]["LightGBM (300k)__k202"]["test_per_class_f1"])
    f1_all = np.array(evals["Optimal 3-Band (VNIR+SWIR)__LightGBM (300k)"]["test_per_class_f1"])
    f1_vnir = np.array(evals["Optimal 3-Band (VNIR-only)__LightGBM (300k)"]["test_per_class_f1"])
    f1_rgb = np.array(evals["Standard RGB__LightGBM (300k)"]["test_per_class_f1"])

    idx = np.argsort(f1_202)
    y = np.arange(len(names))
    h = 0.2

    fig, ax = plt.subplots(figsize=(9.0, 6.8))
    ax.barh(y + 1.5 * h, f1_202[idx], h, label="All 202 Bands", color="#1f77b4")
    ax.barh(y + 0.5 * h, f1_all[idx], h, label="Optimal 3-Band (VNIR+SWIR)", color="#2ca02c")
    ax.barh(y - 0.5 * h, f1_vnir[idx], h, label="Optimal 3-Band (VNIR-only)", color="#9467bd")
    ax.barh(y - 1.5 * h, f1_rgb[idx], h, label="Standard RGB", color="#d62728")

    ax.set_yticks(y)
    ax.set_yticklabels([names[i] for i in idx], fontsize=10.5)
    ax.set_xlabel("Test F1-Score (LightGBM, 300k)", fontsize=12)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.set_xlim(0, 0.92)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=10.5)
    fig.tight_layout()
    out2 = FIGURES_DIR / "exp3_per_crop_f1.png"
    fig.savefig(out2, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out2}")


def plot_exp3_confusion_matrix(exp2: dict) -> None:
    """Plot 15x15 row-normalized test confusion matrix for Optimal 3-Band (VNIR-only) LightGBM."""
    entry = exp2["evaluations"].get("Optimal 3-Band (VNIR-only)__LightGBM (300k)", {})
    cm_raw = entry.get("test_confusion_matrix")
    if cm_raw is None:
        print("  Skipping confusion matrix (not yet in exp2_3band_results.json; run with --only-cm).")
        return

    cm = np.asarray(cm_raw, dtype=np.float64)
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    f1_vnir = np.asarray(entry["test_per_class_f1"], dtype=np.float64)

    short_map = {
        "grain_maize_corn_popcorn": "Grain Maize",
        "vineyards_wine_vine_rebland_grapes": "Vineyards / Grapes",
        "olive_plantations": "Olive Plantations",
        "sunflower": "Sunflower",
        "orchards_fruits": "Orchards / Fruits",
        "soy_soybeans": "Soybeans",
        "cotton": "Cotton",
        "walnuts": "Walnuts",
        "triticale": "Triticale",
        "legumes_dried_pulses_protein_crops": "Legumes / Pulses",
        "alfalfa_lucerne": "Alfalfa / Lucerne",
        "lolium_ryegrass": "Lolium Ryegrass",
        "clover": "Clover",
        "almond": "Almond",
        "other_dry_pulses": "Other Dry Pulses",
    }
    raw_names = exp2["config"]["class_names"]
    labels = [short_map.get(c, c.replace("_", " ").title()) for c in raw_names]

    # Sort classes by descending 3-band F1 so major/well-classified crops sit top-left
    order = np.argsort(f1_vnir)[::-1]
    mat = row_pct[np.ix_(order, order)]
    ordered_labels = [labels[i] for i in order]

    fig, ax = plt.subplots(figsize=(9.4, 8.2))
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=65.0, aspect="auto")

    n = len(ordered_labels)
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            if val >= 0.5:
                txt_color = "white" if val >= 34.0 else "black"
                weight = "bold" if i == j else "normal"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=txt_color, fontsize=8.3, fontweight=weight)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(ordered_labels, rotation=42, ha="right", fontsize=9.3)
    ax.set_yticklabels(ordered_labels, fontsize=9.3)
    ax.set_xlabel("Predicted Crop Class", fontsize=11.5)
    ax.set_ylabel("True Crop Class", fontsize=11.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Share of True Class Pixels (%)", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9.5)

    fig.tight_layout()
    out = FIGURES_DIR / "exp3_confusion_matrix.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_exp4(exp2: dict, exp4: dict) -> None:
    df = pd.DataFrame(exp4["runs"].values())
    cwls = exp4["config"]["center_wavelengths_nm"]

    # --- Exp 4a: FWHM Curve ---
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5))
    for model_name, color, marker in [
        ("LightGBM (300k)", "#1f77b4", "o"),
        ("Random Forest (300k)", "#ff7f0e", "s"),
    ]:
        sub = df[df["model"] == model_name].sort_values("fwhm_nm")
        axes[0].plot(sub["fwhm_nm"], sub["test_macro_f1"], marker=marker, color=color, linewidth=2.2, label=model_name)
        axes[1].plot(sub["fwhm_nm"], sub["test_oa"], marker=marker, color=color, linewidth=2.2, label=model_name)

    grn_f1 = exp2["evaluations"]["Standard Green-Red-NIR__Random Forest (300k)"]["test_macro_f1"]
    rgb_f1 = exp2["evaluations"]["Standard RGB__Random Forest (300k)"]["test_macro_f1"]
    axes[0].axhline(grn_f1, color="#2ca02c", linestyle="--", linewidth=1.5, alpha=0.85, label=f"Green-Red-NIR (RF: {grn_f1:.3f})")
    axes[0].axhline(rgb_f1, color="#d62728", linestyle=":", linewidth=1.6, alpha=0.9, label=f"Standard RGB (RF: {rgb_f1:.3f})")

    xticks = [9.3, 20, 25, 40, 50, 60, 80, 100]
    xlabels = ["Native", "20", "25", "40", "50", "60", "80", "100"]
    for idx_ax, (ax, ylabel, title) in enumerate([
        (axes[0], "Test Macro F1", "Test Macro F1 vs. Optical Filter FWHM"),
        (axes[1], "Test Overall Accuracy", "Test Overall Accuracy vs. Optical Filter FWHM"),
    ]):
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9.8)
        ax.tick_params(axis="y", labelsize=10.5)
        ax.set_xlabel("Simulated Optical Bandpass Filter FWHM (nm)", fontsize=11.5)
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.set_title(title, fontsize=12.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9.5, loc="lower left" if idx_ax == 0 else "center left")

    fig.tight_layout()
    out1 = FIGURES_DIR / "exp4_fwhm_curve.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out1}")

    # --- Exp 4b: Gaussian Filter Response Illustration ---
    wl_grid = np.linspace(620, 1080, 1000)
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    colors = ["#d62728", "#2ca02c", "#1f77b4"]
    band_labels = [
        f"Band 1: {cwls[0]:.1f} nm (Red Edge)",
        f"Band 2: {cwls[1]:.1f} nm (NIR)",
        f"Band 3: {cwls[2]:.1f} nm (Water Absorption)",
    ]
    styles = [
        (10, "-", 2.2, 0.95, "10 nm (Native 8.4–10.7 nm)"),
        (25, "--", 2.0, 0.85, "25 nm FWHM"),
        (50, "-.", 1.9, 0.80, "50 nm FWHM"),
        (100, ":", 2.0, 0.80, "100 nm FWHM"),
    ]
    for fwhm, ls, lw, alpha, _ in styles:
        sigma = fwhm / FWHM_TO_SIGMA
        for b_i, cwl in enumerate(cwls):
            resp = np.where(wl_grid <= 1000.0, np.exp(-0.5 * ((wl_grid - cwl) / sigma) ** 2), 0.0)
            ax.plot(wl_grid, resp, color=colors[b_i], linestyle=ls, linewidth=lw, alpha=alpha)

    ax.axvline(1000.0, color="#333333", linestyle="--", linewidth=1.6, alpha=0.85, label="Si-CMOS cutoff (1,000 nm)")
    ax.text(1004.0, 0.56, "Si-CMOS\ncutoff\n(1,000 nm)", fontsize=8.8, color="#333333", va="center")

    band_handles = [Line2D([0], [0], color=colors[i], linewidth=2.6, label=band_labels[i]) for i in range(3)]
    style_handles = [Line2D([0], [0], color="black", linestyle=ls, linewidth=lw, label=flabel) for _, ls, lw, _, flabel in styles]
    leg1 = ax.legend(handles=band_handles, loc="upper left", fontsize=9.8, title="Selected Center Wavelengths", title_fontsize=10.3)
    ax.add_artist(leg1)
    ax.legend(handles=style_handles, loc="upper right", fontsize=9.8, title="Filter Bandwidth (FWHM)", title_fontsize=10.3)

    ax.set_xlim(620, 1080)
    ax.set_ylim(0, 1.44)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ax.set_ylabel("Normalized Filter Transmission", fontsize=12)
    ax.tick_params(axis="both", labelsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    out2 = FIGURES_DIR / "exp4_filter_responses.png"
    fig.savefig(out2, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out2}")


def main() -> None:
    print("=== Regenerating All Experiment Figures (300 DPI) ===")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((RESULTS_DIR / "exp1_band_reduction.json").read_text(encoding="utf-8"))
    exp2 = json.loads((RESULTS_DIR / "exp2_3band_results.json").read_text(encoding="utf-8"))
    exp4 = json.loads((RESULTS_DIR / "exp4_fwhm_results.json").read_text(encoding="utf-8"))

    plot_exp1(exp1)
    plot_exp2_and_exp3(exp1, exp2)
    plot_exp3_confusion_matrix(exp2)
    plot_exp4(exp2, exp4)
    print("Done! All experiment figures updated.")


if __name__ == "__main__":
    main()
