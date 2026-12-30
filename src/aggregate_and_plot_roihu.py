r"""Aggregate verified Roihu JSONs into final CSV tables & 300-DPI thesis figures.

Reads directly from `results/roihu/{exp1,exp2,exp2_eval,exp2_intersection,exp4_fwhm}/`
(zero model training; runs in ~5 seconds) and writes:
  - CSV tables in `results/final_tables/`:
      * table_exp1_band_reduction.csv
      * table_exp2_2_k3_cross_matrix.csv
      * table_exp2_3_intersection.csv
      * table_exp3_per_crop_f1.csv
      * table_exp4_fwhm.csv / table_exp4_fwhm_k5.csv
      * table_s2_srf_multiband.csv / table_beam_seed_stability_k12.csv / table_random_k3_baselines.csv
  - 300-DPI A4-readable thesis figures in `figures/`:
      * exp1_band_reduction_curve.png
      * exp2_3band_comparison.png
      * exp2_3_intersection_curve.png
      * exp3_per_crop_f1.png
      * exp3_confusion_matrix.png        (RF on locked 3-band VNIR [54,57,74], 5-seed mean)
      * exp3_confusion_matrix_lgbm.png   (LGBM on locked 3-band VNIR [54,57,74], 5-seed mean)
      * exp4_fwhm_curve.png / exp4_fwhm_k3_vs_k5.png
      * exp4_filter_responses.png

Usage (inside activated .venv):
  python src\aggregate_and_plot_roihu.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from utils import FIGURES_DIR, RESULTS_DIR, load_metadata


ROIHU_DIR = RESULTS_DIR / "roihu"
TABLES_DIR = RESULTS_DIR / "final_tables"
SEEDS = [42, 101, 202, 303, 404]
FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))

SHORT_CROP_NAMES = {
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


def load_j(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


# =========================================================================
# 1. AGGREGATE TABLES
# =========================================================================
def aggregate_exp1() -> pd.DataFrame:
    rows = []
    for model in ("lgbm", "rf"):
        for k in (202, 100, 50, 20, 10, 5, 4, 3):
            docs = [load_j(ROIHU_DIR / "exp1" / f"{model}_k{k}_seed{s}.json") for s in SEEDS]
            vf_m, vf_s = mean_std([d["val_macro_f1"] for d in docs])
            tf_m, tf_s = mean_std([d["test_macro_f1"] for d in docs])
            vo_m, vo_s = mean_std([d["val_oa"] for d in docs])
            to_m, to_s = mean_std([d["test_oa"] for d in docs])
            rows.append({
                "model": "LightGBM" if model == "lgbm" else "Random Forest",
                "model_key": model,
                "ranking_source": "LGBM Gain" if model == "lgbm" else "RF MDI",
                "k": k,
                "n_seeds": len(docs),
                "val_f1_mean": round(vf_m, 4),
                "val_f1_std": round(vf_s, 4),
                "test_f1_mean": round(tf_m, 4),
                "test_f1_std": round(tf_s, 4),
                "val_oa_mean": round(vo_m, 4),
                "test_oa_mean": round(to_m, 4),
                "test_oa_std": round(to_s, 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_exp1_band_reduction.csv", index=False)
    return df


def aggregate_exp2_2() -> pd.DataFrame:
    order = [
        ("vnir_only", "LGBM Beam (VNIR-only, locked)"),
        ("vnir_swir", "LGBM Beam (VNIR+SWIR)"),
        ("rf_beam_vnir_swir", "RF Beam (VNIR+SWIR)"),
        ("rf_beam_vnir_only", "RF Beam (VNIR-only)"),
        ("s2_re", "Sentinel-2 RE Proxy"),
        ("s2_srf_re", "Sentinel-2A SRF RE (B5/B6/B8A)"),
        ("s2_cir", "Sentinel-2 CIR Proxy"),
        ("s2_srf_cir", "Sentinel-2A SRF CIR (B3/B4/B8)"),
        ("s2_rgb", "Sentinel-2 RGB Proxy"),
        ("s2_srf_rgb", "Sentinel-2A SRF RGB (B2/B3/B4)"),
    ]
    rows = []
    for bkey, label in order:
        paths = [ROIHU_DIR / "exp2_eval" / f"{m}_{bkey}_seed{s}.json" for m in ("lgbm", "rf") for s in SEEDS]
        if not all(p.exists() for p in paths):
            continue
        for model in ("lgbm", "rf"):
            docs = [load_j(ROIHU_DIR / "exp2_eval" / f"{model}_{bkey}_seed{s}.json") for s in SEEDS]
            vf_m, vf_s = mean_std([d["val_macro_f1"] for d in docs])
            tf_m, tf_s = mean_std([d["test_macro_f1"] for d in docs])
            to_m, to_s = mean_std([d["test_oa"] for d in docs])
            wls = sorted(round(float(w), 1) for w in docs[0]["wavelengths_nm"])
            raw_cols = docs[0].get("band_indices")
            if raw_cols:
                band_spec = str(sorted(int(b) for b in raw_cols))
            else:
                s2_b = docs[0].get("s2_bands", [])
                band_spec = f"S2A SRF ({'/'.join(s2_b)})"
            rows.append({
                "band_set_key": bkey,
                "band_set_label": label,
                "band_indices": band_spec,
                "wavelengths_nm": ", ".join(f"{w:.1f}" for w in wls),
                "model": "LightGBM" if model == "lgbm" else "Random Forest",
                "model_key": model,
                "n_seeds": len(docs),
                "val_f1_mean": round(vf_m, 4),
                "val_f1_std": round(vf_s, 4),
                "test_f1_mean": round(tf_m, 4),
                "test_f1_std": round(tf_s, 4),
                "test_oa_mean": round(to_m, 4),
                "test_oa_std": round(to_s, 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_exp2_2_k3_cross_matrix.csv", index=False)
    return df


def aggregate_exp2_3() -> pd.DataFrame:
    k3_eval_map = {
        ("lgbm", "beam_vnir_only"): "vnir_only",
        ("lgbm", "beam_vnir_swir"): "vnir_swir",
        ("rf", "beam_vnir_only"): "rf_beam_vnir_only",
        ("rf", "beam_vnir_swir"): "rf_beam_vnir_swir",
    }
    rows = []
    for model in ("lgbm", "rf"):
        for k in (3, 5, 10, 20):
            for arm, arm_label in [
                ("importance", "Own Importance (Tuned)"),
                ("beam_vnir_only", "Own Beam (VNIR-only)"),
                ("beam_vnir_swir", "Own Beam (VNIR+SWIR)"),
            ]:
                if k == 3 and arm != "importance":
                    bkey = k3_eval_map[(model, arm)]
                    docs = [load_j(ROIHU_DIR / "exp2_eval" / f"{model}_{bkey}_seed{s}.json") for s in SEEDS]
                else:
                    docs = [load_j(ROIHU_DIR / "exp2_intersection" / f"{model}_{arm}_k{k}_seed{s}.json") for s in SEEDS]
                vf_m, vf_s = mean_std([d["val_macro_f1"] for d in docs])
                tf_m, tf_s = mean_std([d["test_macro_f1"] for d in docs])
                to_m, to_s = mean_std([d["test_oa"] for d in docs])
                rows.append({
                    "model": "LightGBM" if model == "lgbm" else "Random Forest",
                    "model_key": model,
                    "k": k,
                    "arm_key": arm,
                    "arm_label": arm_label,
                    "n_seeds": len(docs),
                    "val_f1_mean": round(vf_m, 4),
                    "val_f1_std": round(vf_s, 4),
                    "test_f1_mean": round(tf_m, 4),
                    "test_f1_std": round(tf_s, 4),
                    "test_oa_mean": round(to_m, 4),
                    "test_oa_std": round(to_s, 4),
                })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_exp2_3_intersection.csv", index=False)
    return df


def aggregate_exp3_per_crop(classes_meta: list[dict]) -> pd.DataFrame:
    cnames = [c["name"] for c in classes_meta]
    lgb_202 = np.mean([load_j(ROIHU_DIR / "exp1" / f"lgbm_k202_seed{s}.json")["test_per_class_f1"] for s in SEEDS], axis=0)
    rf_202 = np.mean([load_j(ROIHU_DIR / "exp1" / f"rf_k202_seed{s}.json")["test_per_class_f1"] for s in SEEDS], axis=0)
    lgb_3 = np.mean([load_j(ROIHU_DIR / "exp2_eval" / f"lgbm_vnir_only_seed{s}.json")["test_per_class_f1"] for s in SEEDS], axis=0)
    rf_3 = np.mean([load_j(ROIHU_DIR / "exp2_eval" / f"rf_vnir_only_seed{s}.json")["test_per_class_f1"] for s in SEEDS], axis=0)
    rf_rgb = np.mean([load_j(ROIHU_DIR / "exp2_eval" / f"rf_s2_srf_rgb_seed{s}.json")["test_per_class_f1"] for s in SEEDS], axis=0)

    rows = []
    for i, cname in enumerate(cnames):
        rows.append({
            "class_idx": i,
            "class_name": cname,
            "short_name": SHORT_CROP_NAMES.get(cname, cname.replace("_", " ").title()),
            "lgbm_202_f1": round(float(lgb_202[i]), 4),
            "rf_202_f1": round(float(rf_202[i]), 4),
            "lgbm_3_vnir_f1": round(float(lgb_3[i]), 4),
            "rf_3_vnir_f1": round(float(rf_3[i]), 4),
            "rf_3_s2_srf_rgb_f1": round(float(rf_rgb[i]), 4),
            "lgbm_retained_pct": round(float(lgb_3[i] / max(lgb_202[i], 1e-9) * 100.0), 1),
            "rf_retained_pct": round(float(rf_3[i] / max(rf_202[i], 1e-9) * 100.0), 1),
        })
    df = pd.DataFrame(rows).sort_values("lgbm_202_f1", ascending=False).reset_index(drop=True)
    df.to_csv(TABLES_DIR / "table_exp3_per_crop_f1.csv", index=False)
    return df


def aggregate_s2_srf_multiband() -> pd.DataFrame | None:
    multi_dir = ROIHU_DIR / "exp2_eval_s2_srf_multi"
    order = [
        ("s2_srf_vnir8", "Sentinel-2A SRF 8-Band VNIR (B2-B8A)"),
        ("s2_srf_land9", "Sentinel-2A SRF 9-Band L2A Land (B2-B8A, B12)"),
        ("s2_srf_all11", "Sentinel-2A SRF 11-Band All-Intact (B1-B9, B12)"),
    ]
    rows = []
    for bkey, label in order:
        paths = [multi_dir / f"{m}_{bkey}_seed{s}.json" for m in ("lgbm", "rf") for s in SEEDS]
        if not all(p.exists() for p in paths):
            continue
        for model in ("lgbm", "rf"):
            docs = [load_j(multi_dir / f"{model}_{bkey}_seed{s}.json") for s in SEEDS]
            vf_m, vf_s = mean_std([d["val_macro_f1"] for d in docs])
            tf_m, tf_s = mean_std([d["test_macro_f1"] for d in docs])
            to_m, to_s = mean_std([d["test_oa"] for d in docs])
            s2_b = docs[0].get("s2_bands", [])
            rows.append({
                "band_set_key": bkey,
                "band_set_label": label,
                "k": int(docs[0]["k"]),
                "s2_bands": "/".join(s2_b),
                "model": "LightGBM" if model == "lgbm" else "Random Forest",
                "model_key": model,
                "n_seeds": len(docs),
                "val_f1_mean": round(vf_m, 4),
                "val_f1_std": round(vf_s, 4),
                "test_f1_mean": round(tf_m, 4),
                "test_f1_std": round(tf_s, 4),
                "test_oa_mean": round(to_m, 4),
                "test_oa_std": round(to_s, 4),
            })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_s2_srf_multiband.csv", index=False)
    return df


def aggregate_beam_seed_stability() -> pd.DataFrame | None:
    rows = []
    specs = [
        ("LightGBM", "lgbm", "VNIR-only", "beam_vnir_only", False),
        ("LightGBM", "lgbm", "VNIR+SWIR", "beam_vnir_swir", False),
        ("Random Forest", "rf", "VNIR-only", "beam_rf_vnir_only", True),
        ("Random Forest", "rf", "VNIR+SWIR", "beam_rf_vnir_swir", True),
    ]
    for mlabel, mkey, mode, prefix, is_rf in specs:
        for s in (42, 101, 202):
            fn = f"{prefix}_k20_seed42.json" if s == 42 else f"{prefix}_k12_seed{s}.json"
            p = ROIHU_DIR / "exp2" / fn
            if not p.exists():
                continue
            d = load_j(p)
            if not is_rf:
                r3 = d["results_by_k"]["3"]
                b3 = r3["band_indices"]
                w3 = sorted(round(float(w), 1) for w in r3["center_wavelengths_nm"])
                f3 = float(r3["winner_full_val_macro_f1"])
                swir_k = next((k for k in range(3, 13) if any(w > 1000.0 for w in d["results_by_k"][str(k)]["center_wavelengths_nm"])), None)
                f10 = float(d["results_by_k"]["10"]["winner_full_val_macro_f1"])
                f12 = float(d["results_by_k"]["12"]["winner_full_val_macro_f1"])
            else:
                t3 = d["top10_per_step"]["k3"][0]
                b3 = t3["bands"]
                w3 = sorted(round(float(w), 1) for w in t3["center_wavelengths_nm"])
                f3 = float(t3["val_macro_f1"])
                swir_k = next((k for k in range(1, 13) if any(w > 1000.0 for w in d["top10_per_step"][f"k{k}"][0]["center_wavelengths_nm"])), None)
                f10 = float(d["top10_per_step"]["k10"][0]["val_macro_f1"])
                f12 = float(d["top10_per_step"]["k12"][0]["val_macro_f1"])
            rows.append({
                "model": mlabel,
                "model_key": mkey,
                "mode": mode,
                "seed": s,
                "k3_band_indices": str(b3),
                "k3_wavelengths_nm": ", ".join(f"{w:.1f}" for w in w3),
                "k3_val_f1": round(f3, 4),
                "k10_val_f1": round(f10, 4),
                "k12_val_f1": round(f12, 4),
                "first_swir_k": swir_k if swir_k is not None else "None (VNIR-only)",
            })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_beam_seed_stability_k12.csv", index=False)
    return df


def aggregate_exp4_k5() -> pd.DataFrame | None:
    d_dir = ROIHU_DIR / "exp4_fwhm_k5"
    fwhm_args = ["native", "20", "30", "50", "100"]
    rows = []
    for model in ("lgbm", "rf"):
        for fa in fwhm_args:
            paths = [d_dir / f"{model}_k5_fwhm{fa}_seed{s}.json" for s in SEEDS]
            if not all(p.exists() for p in paths):
                return None
            docs = [load_j(p) for p in paths]
            vf_m, vf_s = mean_std([d["val_macro_f1"] for d in docs])
            tf_m, tf_s = mean_std([d["test_macro_f1"] for d in docs])
            to_m, to_s = mean_std([d["test_oa"] for d in docs])
            n_bands = [int(fd["n_contributing_bands"]) for fd in docs[0]["filter_details"]]
            rows.append({
                "model": "LightGBM" if model == "lgbm" else "Random Forest",
                "model_key": model,
                "fwhm_arg": fa,
                "fwhm_label": docs[0]["fwhm_label"],
                "fwhm_nm": float(docs[0]["fwhm_nm"]),
                "bands_per_filter": str(n_bands),
                "n_seeds": len(docs),
                "val_f1_mean": round(vf_m, 4),
                "val_f1_std": round(vf_s, 4),
                "test_f1_mean": round(tf_m, 4),
                "test_f1_std": round(tf_s, 4),
                "test_oa_mean": round(to_m, 4),
                "test_oa_std": round(to_s, 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_exp4_fwhm_k5.csv", index=False)
    return df


def aggregate_random_k3() -> pd.DataFrame | None:
    r_dir = ROIHU_DIR / "exp2_eval_random"
    rows = []
    for pool_key, pool_label, prefix in [
        ("rand_vnir", "Random 3-Band (VNIR-only)", "rand_vnir_"),
        ("rand_all", "Random 3-Band (VNIR+SWIR)", "rand_all_"),
    ]:
        for model in ("lgbm", "rf"):
            paths = [r_dir / f"{model}_{prefix}{i}_seed42.json" for i in range(1, 6)]
            if not all(p.exists() for p in paths):
                return None
            docs = [load_j(p) for p in paths]
            for i, d in enumerate(docs, start=1):
                wls = sorted(round(float(w), 1) for w in d["wavelengths_nm"])
                rows.append({
                    "pool_key": pool_key,
                    "pool_label": pool_label,
                    "triplet_id": f"{prefix}{i}",
                    "band_indices": str(sorted(int(b) for b in d["band_indices"])),
                    "wavelengths_nm": ", ".join(f"{w:.1f}" for w in wls),
                    "model": "LightGBM" if model == "lgbm" else "Random Forest",
                    "model_key": model,
                    "val_macro_f1": round(float(d["val_macro_f1"]), 4),
                    "test_macro_f1": round(float(d["test_macro_f1"]), 4),
                    "test_oa": round(float(d["test_oa"]), 4),
                })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_random_k3_baselines.csv", index=False)
    return df


def aggregate_exp4() -> tuple[pd.DataFrame, list[float]]:
    fwhm_args = ["native", "20", "30", "40", "50", "60", "80", "100"]
    rows = []
    cwls = []
    for model in ("lgbm", "rf"):
        for fa in fwhm_args:
            docs = [load_j(ROIHU_DIR / "exp4_fwhm" / f"{model}_fwhm{fa}_seed{s}.json") for s in SEEDS]
            if not cwls:
                cwls = [float(w) for w in docs[0]["center_wavelengths_nm"]]
            vf_m, vf_s = mean_std([d["val_macro_f1"] for d in docs])
            tf_m, tf_s = mean_std([d["test_macro_f1"] for d in docs])
            to_m, to_s = mean_std([d["test_oa"] for d in docs])
            n_bands = [int(fd["n_contributing_bands"]) for fd in docs[0]["filter_details"]]
            rows.append({
                "model": "LightGBM" if model == "lgbm" else "Random Forest",
                "model_key": model,
                "fwhm_arg": fa,
                "fwhm_label": docs[0]["fwhm_label"],
                "fwhm_nm": float(docs[0]["fwhm_nm"]),
                "bands_per_filter": str(n_bands),
                "n_seeds": len(docs),
                "val_f1_mean": round(vf_m, 4),
                "val_f1_std": round(vf_s, 4),
                "test_f1_mean": round(tf_m, 4),
                "test_f1_std": round(tf_s, 4),
                "test_oa_mean": round(to_m, 4),
                "test_oa_std": round(to_s, 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table_exp4_fwhm.csv", index=False)
    return df, cwls


# =========================================================================
# 2. GENERATE 300-DPI FIGURES
# =========================================================================
def plot_exp1(df1: pd.DataFrame) -> None:
    k_list = [202, 100, 50, 20, 10, 5, 4, 3]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))

    for mkey, label, color, marker in [
        ("lgbm", "LightGBM (Own Gain, 3.63M)", "#1f77b4", "o"),
        ("rf", "Random Forest (Own MDI, 3.63M)", "#ff7f0e", "s"),
    ]:
        sub = df1[df1["model_key"] == mkey].sort_values("k")
        axes[0].errorbar(
            sub["k"], sub["test_f1_mean"], yerr=sub["test_f1_std"],
            marker=marker, color=color, linewidth=2.2, capsize=3, label=label,
        )
        axes[1].errorbar(
            sub["k"], sub["test_oa_mean"], yerr=sub["test_oa_std"],
            marker=marker, color=color, linewidth=2.2, capsize=3, label=label,
        )

    for ax, ylabel, title in [
        (axes[0], "Test Macro F1 (5-Seed Mean)", "Test Macro F1 vs. Number of Bands"),
        (axes[1], "Test Overall Accuracy (5-Seed Mean)", "Test Overall Accuracy vs. Number of Bands"),
    ]:
        ax.set_xscale("log")
        ax.set_xticks(k_list)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.invert_xaxis()
        ax.set_xlabel("Number of Spectral Bands (k, log scale)", fontsize=11.5)
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.set_title(title, fontsize=12.2)
        ax.tick_params(axis="both", labelsize=10.0)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9.8)

    fig.tight_layout()
    out = FIGURES_DIR / "exp1_band_reduction_curve.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_exp2_2(df1: pd.DataFrame, df22: pd.DataFrame, df23: pd.DataFrame | None = None) -> None:
    lgb_202 = float(df1[(df1["model_key"] == "lgbm") & (df1["k"] == 202)]["test_f1_mean"].iloc[0])
    rf_202 = float(df1[(df1["model_key"] == "rf") & (df1["k"] == 202)]["test_f1_mean"].iloc[0])
    if df23 is not None and not df23[(df23["k"] == 3) & (df23["arm_key"] == "importance")].empty:
        lgb_imp3 = float(df23[(df23["model_key"] == "lgbm") & (df23["k"] == 3) & (df23["arm_key"] == "importance")]["test_f1_mean"].iloc[0])
        rf_imp3 = float(df23[(df23["model_key"] == "rf") & (df23["k"] == 3) & (df23["arm_key"] == "importance")]["test_f1_mean"].iloc[0])
        lgb_imp3_sd = float(df23[(df23["model_key"] == "lgbm") & (df23["k"] == 3) & (df23["arm_key"] == "importance")]["test_f1_std"].iloc[0])
        rf_imp3_sd = float(df23[(df23["model_key"] == "rf") & (df23["k"] == 3) & (df23["arm_key"] == "importance")]["test_f1_std"].iloc[0])
        imp3_label = "Naive Top-3\n(Tuned)"
    else:
        lgb_imp3 = float(df1[(df1["model_key"] == "lgbm") & (df1["k"] == 3)]["test_f1_mean"].iloc[0])
        rf_imp3 = float(df1[(df1["model_key"] == "rf") & (df1["k"] == 3)]["test_f1_mean"].iloc[0])
        lgb_imp3_sd = float(df1[(df1["model_key"] == "lgbm") & (df1["k"] == 3)]["test_f1_std"].iloc[0])
        rf_imp3_sd = float(df1[(df1["model_key"] == "rf") & (df1["k"] == 3)]["test_f1_std"].iloc[0])
        imp3_label = "Naive Top-3\n(Exp 1)"

    present_keys = set(df22["band_set_key"].unique())
    bar_spec = [
        (None, "All 202 Bands\n(Baseline)"),
        ("s2_srf_re", "Sentinel-2A\nSRF RE"),
        ("vnir_only", "LGBM Beam\n(VNIR-only, locked)"),
        ("rf_beam_vnir_swir", "RF Beam\n(VNIR+SWIR)"),
        ("vnir_swir", "LGBM Beam\n(VNIR+SWIR)"),
        ("rf_beam_vnir_only", "RF Beam\n(VNIR-only)"),
        ("s2_re", "Sentinel-2\nRE Proxy"),
        ("s2_srf_cir", "Sentinel-2A\nSRF CIR"),
        ("s2_cir", "Sentinel-2\nCIR Proxy"),
        ("s2_srf_rgb", "Sentinel-2A\nSRF RGB"),
        ("s2_rgb", "Sentinel-2\nRGB Proxy"),
        ("imp3", imp3_label),
    ]
    bar_spec = [(k, lbl) for k, lbl in bar_spec if k in (None, "imp3") or k in present_keys]
    keys = [k for k, _ in bar_spec]
    labels = [lbl for _, lbl in bar_spec]

    def get_vals(mkey: str) -> tuple[list[float], list[float]]:
        means, stds = [], []
        for k in keys:
            if k is None:
                means.append(lgb_202 if mkey == "lgbm" else rf_202)
                stds.append(float(df1[(df1["model_key"] == mkey) & (df1["k"] == 202)]["test_f1_std"].iloc[0]))
            elif k == "imp3":
                means.append(lgb_imp3 if mkey == "lgbm" else rf_imp3)
                stds.append(lgb_imp3_sd if mkey == "lgbm" else rf_imp3_sd)
            else:
                r = df22[(df22["band_set_key"] == k) & (df22["model_key"] == mkey)].iloc[0]
                means.append(float(r["test_f1_mean"]))
                stds.append(float(r["test_f1_std"]))
        return means, stds

    l_m, l_s = get_vals("lgbm")
    r_m, r_s = get_vals("rf")

    x = np.arange(len(labels))
    w = 0.37
    fig_w = 11.4 if len(labels) > 9 else 9.8
    fig, ax = plt.subplots(figsize=(fig_w, 5.0))
    b1 = ax.bar(x - w / 2, l_m, w, yerr=l_s, capsize=2.5, label="LightGBM (3.63M, 5 seeds)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, r_m, w, yerr=r_s, capsize=2.5, label="Random Forest (3.63M, 5 seeds)", color="#ff7f0e")

    from decimal import Decimal, ROUND_HALF_UP
    val_fs = 7.6 if len(labels) > 9 else 8.4
    for bars, stds in ((b1, l_s), (b2, r_s)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            lbl = str(Decimal(f"{h:.4f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.008, lbl, ha="center", va="bottom", fontsize=val_fs)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24 if len(labels) > 9 else 20, ha="right", fontsize=9.1 if len(labels) > 9 else 9.4)
    ax.set_ylabel("Test Macro F1 (5-Seed Mean)", fontsize=11.5)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_ylim(0, max(max(l_m), max(r_m)) + 0.085)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=10.2, loc="upper right")
    fig.tight_layout()
    out = FIGURES_DIR / "exp2_3band_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_exp2_3(df1: pd.DataFrame, df23: pd.DataFrame, df_s2m: pd.DataFrame | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), sharey=True)
    ks = [3, 5, 10, 20]
    styles = [
        ("beam_vnir_swir", "Own Beam (VNIR+SWIR)", "#2ca02c", "o", "-"),
        ("beam_vnir_only", "Own Beam (VNIR-only)", "#9467bd", "s", "--"),
        ("importance", "Own Importance (Tuned)", "#d62728", "^", ":"),
    ]
    s2_order = [
        ("s2_srf_vnir8", "8B"),
        ("s2_srf_land9", "9B"),
        ("s2_srf_all11", "11B"),
    ]

    for ax, mkey, title in [
        (axes[0], "lgbm", "LightGBM (3.63M, 5 Seeds)"),
        (axes[1], "rf", "Random Forest (3.63M, 5 Seeds)"),
    ]:
        ceil_202 = float(df1[(df1["model_key"] == mkey) & (df1["k"] == 202)]["test_f1_mean"].iloc[0])
        ax.axhline(ceil_202, color="#333333", linestyle="-.", linewidth=1.4, alpha=0.8, label=f"202-Band Ceiling ({ceil_202:.3f})")

        for akey, alabel, color, marker, ls in styles:
            sub = df23[(df23["model_key"] == mkey) & (df23["arm_key"] == akey)].sort_values("k")
            ax.errorbar(
                sub["k"], sub["test_f1_mean"], yerr=sub["test_f1_std"],
                color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6.5, capsize=3, label=alabel,
            )

        if df_s2m is not None:
            s2_ks, s2_means, s2_stds, s2_tags = [], [], [], []
            for skey, stag in s2_order:
                sub_s2 = df_s2m[(df_s2m["band_set_key"] == skey) & (df_s2m["model_key"] == mkey)]
                if not sub_s2.empty:
                    r = sub_s2.iloc[0]
                    s2_ks.append(float(r["k"]))
                    s2_means.append(float(r["test_f1_mean"]))
                    s2_stds.append(float(r["test_f1_std"]))
                    s2_tags.append(stag)
            if s2_ks:
                ax.errorbar(
                    s2_ks, s2_means, yerr=s2_stds,
                    color="#1f77b4", marker="D", linestyle="-", linewidth=1.3, markersize=6.8,
                    markeredgecolor="#0d3b66", markeredgewidth=0.8, capsize=2.5,
                    label="ESA S2A SRF (8 / 9 / 11-Band)", zorder=5,
                )
                offsets = {"8B": (-0.2, -0.022), "9B": (0.25, -0.022), "11B": (0.55, -0.018)}
                for xk, ym, tag in zip(s2_ks, s2_means, s2_tags):
                    dx, dy = offsets.get(tag, (0.0, -0.02))
                    ax.text(xk + dx, ym + dy, tag, color="#0d3b66", fontsize=8.3, fontweight="bold", ha="center", va="top")

        ax.set_xticks([3, 5, 8, 10, 20] if df_s2m is not None else ks)
        ax.set_xticklabels([str(k) for k in ([3, 5, 8, 10, 20] if df_s2m is not None else ks)], fontsize=9.8)
        ax.set_xlabel("Number of Spectral Bands (k)", fontsize=11.5)
        ax.set_title(title, fontsize=12.0, fontweight="bold")
        ax.tick_params(axis="y", labelsize=10.2)
        ax.set_ylim(0.18, 0.59)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.6, loc="lower right", framealpha=0.94)

    axes[0].set_ylabel("Test Macro F1 (5-Seed Mean)", fontsize=11.5)
    fig.tight_layout()
    out = FIGURES_DIR / "exp2_3_intersection_curve.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_exp3_per_crop(df3: pd.DataFrame) -> None:
    sub = df3.sort_values("lgbm_202_f1", ascending=True).reset_index(drop=True)
    y = np.arange(len(sub))
    h = 0.2

    fig, ax = plt.subplots(figsize=(9.2, 6.8))
    ax.barh(y + 1.5 * h, sub["lgbm_202_f1"], h, label="All 202 Bands (LightGBM)", color="#1f77b4")
    ax.barh(y + 0.5 * h, sub["rf_202_f1"], h, label="All 202 Bands (Random Forest)", color="#aec7e8")
    ax.barh(y - 0.5 * h, sub["rf_3_vnir_f1"], h, label="Optimal 3-Band VNIR (RF, 713/734/864 nm)", color="#2ca02c")
    ax.barh(y - 1.5 * h, sub["rf_3_s2_srf_rgb_f1"], h, label="Sentinel-2A SRF RGB (RF)", color="#d62728")

    ax.set_yticks(y)
    ax.set_yticklabels(sub["short_name"], fontsize=10.3)
    ax.set_xlabel("Test F1-Score (Full 3.63M, 5-Seed Mean)", fontsize=11.5)
    ax.tick_params(axis="x", labelsize=10.2)
    ax.set_xlim(0, 0.92)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9.8)
    fig.tight_layout()
    out = FIGURES_DIR / "exp3_per_crop_f1.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_exp3_confusion_matrix(classes_meta: list[dict], model_key: str, out_name: str) -> None:
    docs = [load_j(ROIHU_DIR / "exp2_eval" / f"{model_key}_vnir_only_seed{s}.json") for s in SEEDS]
    cm = np.mean([np.asarray(d["test_confusion_matrix"], dtype=np.float64) for d in docs], axis=0)
    f1_mean = np.mean([np.asarray(d["test_per_class_f1"], dtype=np.float64) for d in docs], axis=0)

    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    labels = [SHORT_CROP_NAMES.get(c["name"], c["name"].replace("_", " ").title()) for c in classes_meta]

    order = np.argsort(f1_mean)[::-1]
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
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(ordered_labels, fontsize=9.3)
    ax.set_xlabel("Predicted Crop Class", fontsize=11.5)
    ax.set_ylabel("True Crop Class", fontsize=11.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Share of True Class Pixels (%, 5-Seed Mean)", fontsize=10.3)
    cbar.ax.tick_params(labelsize=9.5)

    fig.tight_layout()
    out = FIGURES_DIR / out_name
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_exp4(df22: pd.DataFrame, df4: pd.DataFrame, cwls: list[float]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5))
    for mkey, label, color, marker in [
        ("lgbm", "LightGBM (3.63M, 5 seeds)", "#1f77b4", "o"),
        ("rf", "Random Forest (3.63M, 5 seeds)", "#ff7f0e", "s"),
    ]:
        sub = df4[df4["model_key"] == mkey].sort_values("fwhm_nm")
        axes[0].errorbar(
            sub["fwhm_nm"], sub["test_f1_mean"], yerr=sub["test_f1_std"],
            marker=marker, color=color, linewidth=2.2, capsize=3, label=label,
        )
        axes[1].errorbar(
            sub["fwhm_nm"], sub["test_oa_mean"], yerr=sub["test_oa_std"],
            marker=marker, color=color, linewidth=2.2, capsize=3, label=label,
        )

    cir_key = "s2_srf_cir" if (df22["band_set_key"] == "s2_srf_cir").any() else "s2_cir"
    rgb_key = "s2_srf_rgb" if (df22["band_set_key"] == "s2_srf_rgb").any() else "s2_rgb"
    cir_lbl = "S2A SRF CIR" if cir_key == "s2_srf_cir" else "S2 CIR Proxy"
    rgb_lbl = "S2A SRF RGB" if rgb_key == "s2_srf_rgb" else "S2 RGB Proxy"
    cir_rf = float(df22[(df22["band_set_key"] == cir_key) & (df22["model_key"] == "rf")]["test_f1_mean"].iloc[0])
    rgb_rf = float(df22[(df22["band_set_key"] == rgb_key) & (df22["model_key"] == "rf")]["test_f1_mean"].iloc[0])
    axes[0].axhline(cir_rf, color="#2ca02c", linestyle="--", linewidth=1.5, alpha=0.85, label=f"{cir_lbl} (RF: {cir_rf:.3f})")
    axes[0].axhline(rgb_rf, color="#d62728", linestyle=":", linewidth=1.6, alpha=0.9, label=f"{rgb_lbl} (RF: {rgb_rf:.3f})")

    nat_x = float(df4[df4["fwhm_arg"] == "native"]["fwhm_nm"].iloc[0])
    xticks = [nat_x, 20, 30, 40, 50, 60, 80, 100]
    xlabels = ["Native", "20", "30", "40", "50", "60", "80", "100"]
    for idx_ax, (ax, ylabel, title) in enumerate([
        (axes[0], "Test Macro F1 (5-Seed Mean)", "Test Macro F1 vs. Optical Filter FWHM"),
        (axes[1], "Test Overall Accuracy (5-Seed Mean)", "Test Overall Accuracy vs. Optical Filter FWHM"),
    ]):
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9.6)
        ax.tick_params(axis="y", labelsize=10.2)
        ax.set_xlabel("Simulated Optical Bandpass Filter FWHM (nm)", fontsize=11.5)
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.set_title(title, fontsize=12.2)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9.2, loc="lower left" if idx_ax == 0 else "center left")

    fig.tight_layout()
    out1 = FIGURES_DIR / "exp4_fwhm_curve.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out1}")

    # --- Exp 4b: 2-Panel Stacked Gaussian Filter Responses (k=3 & k=5, clipped to pure EnMAP VNIR 418.2-1,000 nm) ---
    wl_grid = np.linspace(340, 1072, 1600)
    fig, axes_f = plt.subplots(2, 1, figsize=(9.6, 7.4))

    styles = [
        (8.8, "-", 2.1, 0.95, "Native (mean ~8.6–8.8 nm)"),
        (30.0, "--", 1.9, 0.85, "30 nm FWHM"),
        (50.0, "-.", 1.8, 0.80, "50 nm FWHM"),
        (100.0, ":", 2.0, 0.80, "100 nm FWHM"),
    ]
    xticks_wl = [400, 500, 600, 700, 800, 900, 1000]

    # Panel 1: Locked k = 3 VNIR
    ax_a = axes_f[0]
    colors_k3 = ["#d62728", "#2ca02c", "#1f77b4"]
    labels_k3 = [
        f"Band 1: {cwls[0]:.1f} nm (Lower Red-Edge)",
        f"Band 2: {cwls[1]:.1f} nm (Upper Red-Edge)",
        f"Band 3: {cwls[2]:.1f} nm (NIR Plateau)",
    ]
    for fwhm, ls, lw, alpha, _ in styles:
        sigma = fwhm / FWHM_TO_SIGMA
        for b_i, cwl in enumerate(cwls):
            resp = np.where((wl_grid >= 418.24) & (wl_grid <= 1000.0), np.exp(-0.5 * ((wl_grid - cwl) / sigma) ** 2), 0.0)
            ax_a.plot(wl_grid, resp, color=colors_k3[b_i], linestyle=ls, linewidth=lw, alpha=alpha)

    ax_a.axvline(1000.0, color="#333333", linestyle="--", linewidth=1.6, alpha=0.85)
    ax_a.text(1006.0, 0.56, "Si-CMOS\ncutoff\n(1,000 nm)", fontsize=8.5, color="#333333", va="center")
    ax_a.set_title("Optimal Three-Band VNIR Subset (713.3, 734.4, 863.5 nm)", fontsize=11.3, fontweight="bold", loc="left")

    h_k3 = [Line2D([0], [0], color=colors_k3[i], linewidth=2.5, label=labels_k3[i]) for i in range(3)]
    h_st = [Line2D([0], [0], color="black", linestyle=ls, linewidth=lw, label=flabel) for _, ls, lw, _, flabel in styles]
    leg_k3 = ax_a.legend(handles=h_k3, loc="upper left", fontsize=9.1, title="k = 3 Center Wavelengths", title_fontsize=9.6, framealpha=0.95)
    ax_a.add_artist(leg_k3)
    ax_a.legend(handles=h_st, loc="lower left", bbox_to_anchor=(0.0, 0.04), fontsize=8.9, title="Filter Bandwidth (FWHM)", title_fontsize=9.4, framealpha=0.95)
    ax_a.set_xlim(340, 1072)
    ax_a.set_xticks(xticks_wl)
    ax_a.set_ylim(0, 1.18)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Wavelength (nm)", fontsize=11.0)
    ax_a.set_ylabel("Normalized Transmission", fontsize=11.0)
    ax_a.tick_params(axis="both", labelsize=10.0)
    ax_a.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Locked k = 5 VNIR
    ax_b = axes_f[1]
    k5_json = ROIHU_DIR / "exp4_fwhm_k5" / "rf_k5_fwhm100_seed42.json"
    if k5_json.exists():
        cwls_k5 = [float(w) for w in load_j(k5_json)["center_wavelengths_nm"]]
    else:
        cwls_k5 = [444.549, 706.401, 734.431, 879.442, 993.083]
    colors_k5 = ["#9467bd", "#d62728", "#2ca02c", "#1f77b4", "#ff7f0e"]
    labels_k5 = [
        f"Band 1: {cwls_k5[0]:.1f} nm (Blue, clipped <418.2 nm)",
        f"Band 2: {cwls_k5[1]:.1f} nm (Lower Red-Edge)",
        f"Band 3: {cwls_k5[2]:.1f} nm (Upper Red-Edge)",
        f"Band 4: {cwls_k5[3]:.1f} nm (NIR Plateau)",
        f"Band 5: {cwls_k5[4]:.1f} nm (VNIR Edge, clipped >1,000 nm)",
    ]
    for fwhm, ls, lw, alpha, _ in styles:
        f_use = 8.6 if fwhm < 10.0 else fwhm
        sigma = f_use / FWHM_TO_SIGMA
        for b_i, cwl in enumerate(cwls_k5):
            resp = np.where((wl_grid >= 418.24) & (wl_grid <= 1000.0), np.exp(-0.5 * ((wl_grid - cwl) / sigma) ** 2), 0.0)
            ax_b.plot(wl_grid, resp, color=colors_k5[b_i], linestyle=ls, linewidth=lw, alpha=alpha)

    ax_b.axvline(418.24, color="#333333", linestyle="--", linewidth=1.6, alpha=0.85)
    ax_b.text(412.0, 0.56, "EnMAP\nlower limit\n(418.2 nm)", fontsize=8.4, color="#333333", va="center", ha="right")
    ax_b.axvline(1000.0, color="#333333", linestyle="--", linewidth=1.6, alpha=0.85)
    ax_b.text(1006.0, 0.56, "Si-CMOS\ncutoff\n(1,000 nm)", fontsize=8.5, color="#333333", va="center")
    ax_b.set_title("Optimal Five-Band VNIR Subset (444.5, 706.4, 734.4, 879.4, 993.1 nm)", fontsize=11.3, fontweight="bold", loc="left")

    h_k5 = [Line2D([0], [0], color=colors_k5[i], linewidth=2.5, label=labels_k5[i]) for i in range(5)]
    ax_b.legend(handles=h_k5, loc="upper left", ncol=2, fontsize=8.7, title="k = 5 Center Wavelengths", title_fontsize=9.3, framealpha=0.95)
    ax_b.set_xlim(340, 1072)
    ax_b.set_xticks(xticks_wl)
    ax_b.set_ylim(0, 1.46)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Wavelength (nm)", fontsize=11.0)
    ax_b.set_ylabel("Normalized Transmission", fontsize=11.0)
    ax_b.tick_params(axis="both", labelsize=10.0)
    ax_b.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout(h_pad=1.6)
    out2 = FIGURES_DIR / "exp4_filter_responses.png"
    fig.savefig(out2, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out2}")


def plot_exp4_k3_vs_k5(df22: pd.DataFrame, df4: pd.DataFrame, df4_k5: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.7))
    for mkey, color, label_base in [("lgbm", "#1f77b4", "LightGBM"), ("rf", "#ff7f0e", "Random Forest")]:
        s3 = df4[df4["model_key"] == mkey].sort_values("fwhm_nm")
        s5 = df4_k5[df4_k5["model_key"] == mkey].sort_values("fwhm_nm")
        axes[0].errorbar(s5["fwhm_nm"], s5["test_f1_mean"], yerr=s5["test_f1_std"], marker="o", linestyle="-", color=color, linewidth=2.2, capsize=3, label=f"{label_base} (k=5 VNIR)")
        axes[0].errorbar(s3["fwhm_nm"], s3["test_f1_mean"], yerr=s3["test_f1_std"], marker="s", linestyle="--", color=color, linewidth=1.8, alpha=0.75, capsize=2.5, label=f"{label_base} (k=3 VNIR)")
        axes[1].errorbar(s5["fwhm_nm"], s5["test_oa_mean"], yerr=s5["test_oa_std"], marker="o", linestyle="-", color=color, linewidth=2.2, capsize=3, label=f"{label_base} (k=5 VNIR)")
        axes[1].errorbar(s3["fwhm_nm"], s3["test_oa_mean"], yerr=s3["test_oa_std"], marker="s", linestyle="--", color=color, linewidth=1.8, alpha=0.75, capsize=2.5, label=f"{label_base} (k=3 VNIR)")

    # Official broadband ESA Sentinel-2A SRF baselines (RF — stricter/higher of the two models)
    cir_key = "s2_srf_cir" if (df22["band_set_key"] == "s2_srf_cir").any() else "s2_cir"
    rgb_key = "s2_srf_rgb" if (df22["band_set_key"] == "s2_srf_rgb").any() else "s2_rgb"
    cir_rf = float(df22[(df22["band_set_key"] == cir_key) & (df22["model_key"] == "rf")]["test_f1_mean"].iloc[0])
    rgb_rf = float(df22[(df22["band_set_key"] == rgb_key) & (df22["model_key"] == "rf")]["test_f1_mean"].iloc[0])
    axes[0].axhline(cir_rf, color="#2ca02c", linestyle="--", linewidth=1.5, alpha=0.9)
    axes[0].axhline(rgb_rf, color="#d62728", linestyle=":", linewidth=1.7, alpha=0.95)
    axes[0].set_ylim(0.215, 0.392)
    axes[0].text(99.5, cir_rf - 0.0025, f"S2A SRF CIR (RF: {cir_rf:.3f})", color="#1e7e1e", fontsize=8.4, ha="right", va="top", fontweight="semibold")
    axes[0].text(99.5, rgb_rf - 0.0025, f"S2A SRF RGB (RF: {rgb_rf:.3f})", color="#b21f1f", fontsize=8.4, ha="right", va="top", fontweight="semibold")

    for ax, ylabel, title in [
        (axes[0], "Test Macro F1 (5-Seed Mean)", "Test Macro F1: k=3 vs. k=5 VNIR FWHM"),
        (axes[1], "Test Overall Accuracy (5-Seed Mean)", "Test OA: k=3 vs. k=5 VNIR FWHM"),
    ]:
        ax.set_xticks([8.8, 20, 30, 50, 80, 100])
        ax.set_xticklabels(["Native", "20", "30", "50", "80", "100"], fontsize=9.6)
        ax.set_xlabel("Simulated Optical Bandpass Filter FWHM (nm)", fontsize=11.3)
        ax.set_ylabel(ylabel, fontsize=11.3)
        ax.set_title(title, fontsize=12.0)
        ax.grid(True, linestyle="--", alpha=0.4)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=9.0, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "exp4_fwhm_k3_vs_k5.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved: {out}")


def main() -> None:
    print("=== Aggregating Verified Roihu Results & Generating 300-DPI Figures ===")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _, classes_meta = load_metadata()

    df1 = aggregate_exp1()
    df22 = aggregate_exp2_2()
    df23 = aggregate_exp2_3()
    df3 = aggregate_exp3_per_crop(classes_meta)
    df4, cwls = aggregate_exp4()
    df_s2m = aggregate_s2_srf_multiband()
    df_stab = aggregate_beam_seed_stability()
    df4_k5 = aggregate_exp4_k5()
    df_rand = aggregate_random_k3()
    n_tables = 5 + sum(x is not None for x in (df_s2m, df_stab, df4_k5, df_rand))
    print(f"Saved {n_tables} clean CSV tables to {TABLES_DIR}")

    plot_exp1(df1)
    plot_exp2_2(df1, df22, df23)
    plot_exp2_3(df1, df23, df_s2m)
    plot_exp3_per_crop(df3)
    plot_exp3_confusion_matrix(classes_meta, "rf", "exp3_confusion_matrix.png")
    plot_exp3_confusion_matrix(classes_meta, "lgbm", "exp3_confusion_matrix_lgbm.png")
    plot_exp4(df22, df4, cwls)
    if df4_k5 is not None:
        plot_exp4_k3_vs_k5(df22, df4, df4_k5)
    print("Done! All final Roihu tables and 300-DPI figures generated.")


if __name__ == "__main__":
    main()
