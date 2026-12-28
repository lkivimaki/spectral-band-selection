r"""Offline 360-patch cluster bootstrap 95% CIs & paired significance tests (seed=42).

Reads the 28 exported full-3.63M seed=42 test prediction vectors from
`results/roihu/exp5/pred_*_seed42.npy.gz` and ground truth + patch IDs from
`data/pixel_cache/test.npz` (1,050,536 valid test pixels across 360 geographically
disjoint test patches).

Computes:
  1. 360-patch cluster bootstrap 95% CIs (B = 2,000 patch-level resamples) for
     Global Test Macro F1 and Test OA for every model — accounting for spatial
     autocorrelation within each 128x128 EnMAP patch.
  2. Paired model comparisons:
     - Paired 360-patch cluster bootstrap delta Macro F1 (mean, 95% CI, two-sided p)
     - Paired patch-level Wilcoxon signed-rank test on per-patch OA (n = 360 patches)
     - Pixel-level exact asymptotic McNemar test (continuity-corrected chi^2 & p)

Writes:
  - results/patch_significance.json
  - results/final_tables/table_patch_bootstrap_ci.csv
  - results/final_tables/table_paired_significance.csv

Usage (inside activated .venv):
  python src\eval_patch_significance.py
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, wilcoxon
from sklearn.metrics import accuracy_score, f1_score

from utils import CACHE_DIR, RESULTS_DIR


EXP5_DIR = RESULTS_DIR / "roihu" / "exp5"
TABLES_DIR = RESULTS_DIR / "final_tables"
OUT_JSON = RESULTS_DIR / "patch_significance.json"

N_BOOT = 2_000
BOOT_SEED = 42
N_CLASSES = 15

MODEL_LABELS: dict[str, str] = {
    "202_band_lgbm":     "All 202 Bands (LGBM)",
    "202_band_rf":       "All 202 Bands (RF)",
    "beam_vs_k20_lgbm":  "Beam VNIR+SWIR k=20 (LGBM)",
    "beam_vs_k20_rf":    "Beam VNIR+SWIR k=20 (RF)",
    "beam_vs_k10_lgbm":  "Beam VNIR+SWIR k=10 (LGBM)",
    "beam_vs_k10_rf":    "Beam VNIR+SWIR k=10 (RF)",
    "beam_vnir_k10_lgbm": "Beam VNIR-only k=10 (LGBM)",
    "beam_vnir_k10_rf":   "Beam VNIR-only k=10 (RF)",
    "s2_srf_all11_lgbm": "S2A SRF 11-Band Intact (LGBM)",
    "s2_srf_all11_rf":   "S2A SRF 11-Band Intact (RF)",
    "s2_srf_land9_lgbm": "S2A SRF 9-Band L2A Land (LGBM)",
    "s2_srf_land9_rf":   "S2A SRF 9-Band L2A Land (RF)",
    "s2_srf_vnir8_lgbm": "S2A SRF 8-Band VNIR (LGBM)",
    "s2_srf_vnir8_rf":   "S2A SRF 8-Band VNIR (RF)",
    "beam_vnir_k5_lgbm": "Beam VNIR-only k=5 (LGBM)",
    "beam_vnir_k5_rf":   "Beam VNIR-only k=5 (RF)",
    "3_band_lgbm":       "Optimal 3-Band VNIR (LGBM)",
    "3_band_rf":         "Optimal 3-Band VNIR (RF)",
    "s2_srf_re_lgbm":    "S2A SRF RE B5/B6/B8A (LGBM)",
    "s2_srf_re_rf":      "S2A SRF RE B5/B6/B8A (RF)",
    "s2_re_lgbm":        "S2 Narrow RE Proxy (LGBM)",
    "s2_re_rf":          "S2 Narrow RE Proxy (RF)",
    "s2_srf_cir_lgbm":   "S2A SRF CIR B3/B4/B8 (LGBM)",
    "s2_srf_cir_rf":     "S2A SRF CIR B3/B4/B8 (RF)",
    "s2_cir_lgbm":       "S2 Narrow CIR Proxy (LGBM)",
    "s2_cir_rf":         "S2 Narrow CIR Proxy (RF)",
    "s2_srf_rgb_lgbm":   "S2A SRF RGB B2/B3/B4 (LGBM)",
    "s2_srf_rgb_rf":     "S2A SRF RGB B2/B3/B4 (RF)",
    "s2_rgb_lgbm":       "S2 Narrow RGB Proxy (LGBM)",
    "s2_rgb_rf":         "S2 Narrow RGB Proxy (RF)",
}

# Key paired comparisons (A vs B -> delta = A - B)
COMPARISONS: list[tuple[str, str, str]] = [
    ("3-Band VNIR vs. S2A SRF RGB (LGBM)",      "3_band_lgbm",      "s2_srf_rgb_lgbm"),
    ("3-Band VNIR vs. S2A SRF RGB (RF)",        "3_band_rf",        "s2_srf_rgb_rf"),
    ("3-Band VNIR vs. S2A SRF CIR (LGBM)",      "3_band_lgbm",      "s2_srf_cir_lgbm"),
    ("3-Band VNIR vs. S2A SRF CIR (RF)",        "3_band_rf",        "s2_srf_cir_rf"),
    ("3-Band VNIR vs. S2A SRF RE (LGBM)",       "3_band_lgbm",      "s2_srf_re_lgbm"),
    ("3-Band VNIR vs. S2A SRF RE (RF)",         "3_band_rf",        "s2_srf_re_rf"),
    ("S2A SRF RGB vs. Narrow RGB Proxy (LGBM)", "s2_srf_rgb_lgbm",  "s2_rgb_lgbm"),
    ("S2A SRF RGB vs. Narrow RGB Proxy (RF)",   "s2_srf_rgb_rf",    "s2_rgb_rf"),
    ("S2A SRF CIR vs. Narrow CIR Proxy (LGBM)", "s2_srf_cir_lgbm",  "s2_cir_lgbm"),
    ("S2A SRF CIR vs. Narrow CIR Proxy (RF)",   "s2_srf_cir_rf",    "s2_cir_rf"),
    ("S2A SRF RE vs. Narrow RE Proxy (LGBM)",   "s2_srf_re_lgbm",   "s2_re_lgbm"),
    ("S2A SRF RE vs. Narrow RE Proxy (RF)",     "s2_srf_re_rf",     "s2_re_rf"),
    ("Beam k=5 VNIR vs. 3-Band VNIR (LGBM)",    "beam_vnir_k5_lgbm","3_band_lgbm"),
    ("Beam k=5 VNIR vs. 3-Band VNIR (RF)",      "beam_vnir_k5_rf",  "3_band_rf"),
    ("Beam k=10 (V+S) vs. S2A 11-Band (LGBM)",  "beam_vs_k10_lgbm", "s2_srf_all11_lgbm"),
    ("Beam k=10 (V+S) vs. S2A 11-Band (RF)",    "beam_vs_k10_rf",   "s2_srf_all11_rf"),
    ("Beam k=10 (VNIR) vs. S2A 11-Band (LGBM)", "beam_vnir_k10_lgbm", "s2_srf_all11_lgbm"),
    ("Beam k=10 (VNIR) vs. S2A 11-Band (RF)",   "beam_vnir_k10_rf",   "s2_srf_all11_rf"),
    ("Beam k=10 (V+S) vs. S2A 9-Band (LGBM)",   "beam_vs_k10_lgbm", "s2_srf_land9_lgbm"),
    ("Beam k=10 (V+S) vs. S2A 9-Band (RF)",     "beam_vs_k10_rf",   "s2_srf_land9_rf"),
    ("All 202 vs. Beam k=20 (V+S) (LGBM)",      "202_band_lgbm",    "beam_vs_k20_lgbm"),
    ("All 202 vs. Beam k=20 (V+S) (RF)",        "202_band_rf",      "beam_vs_k20_rf"),
]


def load_pred(tag: str) -> np.ndarray:
    path = EXP5_DIR / f"pred_{tag}_seed42.npy.gz"
    with gzip.open(path, "rb") as fh:
        return np.load(fh)


def per_patch_stats(y_true: np.ndarray, y_pred: np.ndarray, patch_inv: np.ndarray, n_patches: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-patch (TP_c, FP_c, FN_c) of shape (n_patches, 15) and per-patch OA (n_patches,)."""
    tp = np.zeros((n_patches, N_CLASSES), dtype=np.int64)
    fp = np.zeros((n_patches, N_CLASSES), dtype=np.int64)
    fn = np.zeros((n_patches, N_CLASSES), dtype=np.int64)
    correct = (y_true == y_pred)

    for c in range(N_CLASSES):
        t_c = (y_true == c)
        p_c = (y_pred == c)
        tp[:, c] = np.bincount(patch_inv[t_c & p_c], minlength=n_patches)
        fp[:, c] = np.bincount(patch_inv[(~t_c) & p_c], minlength=n_patches)
        fn[:, c] = np.bincount(patch_inv[t_c & (~p_c)], minlength=n_patches)

    patch_total = np.bincount(patch_inv, minlength=n_patches).astype(np.float64)
    patch_correct = np.bincount(patch_inv[correct], minlength=n_patches).astype(np.float64)
    patch_oa = patch_correct / np.maximum(patch_total, 1.0)
    return tp, fp, fn, patch_oa


def bootstrap_metrics_from_counts(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    patch_correct: np.ndarray,
    patch_total: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized cluster bootstrap across B resamples using weight matrix (B, n_patches)."""
    # (B, n_patches) @ (n_patches, 15) -> (B, 15)
    b_tp = weights @ tp
    b_fp = weights @ fp
    b_fn = weights @ fn
    denom = 2.0 * b_tp + b_fp + b_fn
    f1_c = np.where(denom > 0, (2.0 * b_tp) / np.maximum(denom, 1.0), 0.0)
    # Match sklearn average="macro" over classes present in ground truth (tp + fn > 0)
    present = (b_tp + b_fn) > 0
    boot_macro_f1 = np.where(present, f1_c, 0.0).sum(axis=1) / np.maximum(present.sum(axis=1), 1)
    boot_oa = (weights @ patch_correct) / np.maximum(weights @ patch_total, 1.0)
    return boot_macro_f1, boot_oa


def main() -> None:
    t0 = time.time()
    print("=== Offline 360-Patch Cluster Bootstrap CIs & Paired Significance Tests ===", flush=True)
    te = np.load(CACHE_DIR / "test.npz")
    y_test = te["y"].astype(np.uint8)
    patch_id = te["patch_id"]
    unique_patches, patch_inv = np.unique(patch_id, return_inverse=True)
    n_patches = len(unique_patches)
    patch_total = np.bincount(patch_inv, minlength=n_patches).astype(np.float64)
    print(f"Loaded test.npz: {len(y_test):,} pixels across {n_patches} geographically disjoint patches", flush=True)

    # Pre-generate shared (N_BOOT, n_patches) multinomial patch-resampling matrix for paired CIs.
    rng = np.random.default_rng(BOOT_SEED)
    idx_draws = rng.integers(0, n_patches, size=(N_BOOT, n_patches))
    weights = np.zeros((N_BOOT, n_patches), dtype=np.float64)
    for b in range(N_BOOT):
        weights[b] = np.bincount(idx_draws[b], minlength=n_patches)

    preds_cache: dict[str, np.ndarray] = {}
    boot_f1_cache: dict[str, np.ndarray] = {}
    boot_oa_cache: dict[str, np.ndarray] = {}
    patch_oa_cache: dict[str, np.ndarray] = {}
    point_f1_cache: dict[str, float] = {}
    point_oa_cache: dict[str, float] = {}

    ci_rows = []
    for tag, label in MODEL_LABELS.items():
        if not (EXP5_DIR / f"pred_{tag}_seed42.npy.gz").exists():
            print(f"  [SKIP] {label:34s}: pred_{tag}_seed42.npy.gz not found yet", flush=True)
            continue
        y_pred = load_pred(tag)
        preds_cache[tag] = y_pred
        pt_f1 = float(f1_score(y_test, y_pred, average="macro"))
        pt_oa = float(accuracy_score(y_test, y_pred))
        point_f1_cache[tag] = pt_f1
        point_oa_cache[tag] = pt_oa

        tp, fp, fn, p_oa = per_patch_stats(y_test, y_pred, patch_inv, n_patches)
        p_corr = p_oa * patch_total
        b_f1, b_oa = bootstrap_metrics_from_counts(tp, fp, fn, p_corr, patch_total, weights)

        boot_f1_cache[tag] = b_f1
        boot_oa_cache[tag] = b_oa
        patch_oa_cache[tag] = p_oa

        f1_lo, f1_hi = np.percentile(b_f1, [2.5, 97.5])
        oa_lo, oa_hi = np.percentile(b_oa, [2.5, 97.5])
        ci_rows.append({
            "tag": tag,
            "model_label": label,
            "test_macro_f1": round(pt_f1, 4),
            "f1_ci95_low": round(float(f1_lo), 4),
            "f1_ci95_high": round(float(f1_hi), 4),
            "f1_boot_se": round(float(np.std(b_f1, ddof=1)), 4),
            "test_oa": round(pt_oa, 4),
            "oa_ci95_low": round(float(oa_lo), 4),
            "oa_ci95_high": round(float(oa_hi), 4),
            "oa_boot_se": round(float(np.std(b_oa, ddof=1)), 4),
        })
        print(
            f"  {label:34s}: F1={pt_f1:.4f} [95% CI {f1_lo:.4f}, {f1_hi:.4f}] | "
            f"OA={pt_oa*100:5.2f}% [{oa_lo*100:5.2f}%, {oa_hi*100:5.2f}%]",
            flush=True,
        )

    print("\n=== Paired Statistical Significance Tests (360 Patches + 1.05M McNemar) ===", flush=True)
    pair_rows = []
    for cname, tag_a, tag_b in COMPARISONS:
        if tag_a not in point_f1_cache or tag_b not in point_f1_cache:
            print(f"  [SKIP] {cname:42s}: missing prediction file(s)", flush=True)
            continue
        delta_pt_f1 = point_f1_cache[tag_a] - point_f1_cache[tag_b]
        delta_pt_oa = point_oa_cache[tag_a] - point_oa_cache[tag_b]

        b_diff_f1 = boot_f1_cache[tag_a] - boot_f1_cache[tag_b]
        d_lo, d_hi = np.percentile(b_diff_f1, [2.5, 97.5])
        # Two-sided bootstrap p-value (with +1/(B+1) continuity floor)
        p_pos = float((np.sum(b_diff_f1 >= 0.0) + 1) / (N_BOOT + 1))
        p_neg = float((np.sum(b_diff_f1 <= 0.0) + 1) / (N_BOOT + 1))
        boot_p = min(1.0, 2.0 * min(p_pos, p_neg))

        # Patch-level Wilcoxon signed-rank on per-patch OA across 360 patches
        diff_patch_oa = patch_oa_cache[tag_a] - patch_oa_cache[tag_b]
        nz = diff_patch_oa != 0
        if np.sum(nz) > 0:
            w_stat, w_p = wilcoxon(diff_patch_oa[nz], alternative="two-sided")
            w_stat, w_p = float(w_stat), float(w_p)
        else:
            w_stat, w_p = 0.0, 1.0
        n_a_wins = int(np.sum(diff_patch_oa > 0))
        n_b_wins = int(np.sum(diff_patch_oa < 0))

        # Exact pixel-level continuity-corrected McNemar's test
        corr_a = (preds_cache[tag_a] == y_test)
        corr_b = (preds_cache[tag_b] == y_test)
        n10 = int(np.sum(corr_a & (~corr_b)))
        n01 = int(np.sum((~corr_a) & corr_b))
        if n10 + n01 > 0:
            mcnemar_chi2 = float(((abs(n10 - n01) - 1.0) ** 2) / (n10 + n01))
            mcnemar_p = float(chi2.sf(mcnemar_chi2, df=1))
        else:
            mcnemar_chi2, mcnemar_p = 0.0, 1.0

        sig_boot = "YES" if (d_lo > 0 or d_hi < 0) else "NO"
        pair_rows.append({
            "comparison": cname,
            "tag_a": tag_a,
            "tag_b": tag_b,
            "f1_a": round(point_f1_cache[tag_a], 4),
            "f1_b": round(point_f1_cache[tag_b], 4),
            "delta_f1": round(delta_pt_f1, 4),
            "delta_f1_ci95_low": round(float(d_lo), 4),
            "delta_f1_ci95_high": round(float(d_hi), 4),
            "boot_f1_p": round(boot_p, 6),
            "boot_ci_excludes_zero": sig_boot,
            "delta_oa_pp": round(delta_pt_oa * 100.0, 2),
            "patches_a_wins": n_a_wins,
            "patches_b_wins": n_b_wins,
            "wilcoxon_oa_p": float(f"{w_p:.3e}"),
            "mcnemar_n10": n10,
            "mcnemar_n01": n01,
            "mcnemar_chi2": round(mcnemar_chi2, 2),
            "mcnemar_p": float(f"{mcnemar_p:.3e}"),
        })
        print(
            f"  {cname:42s}: dF1={delta_pt_f1:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}] (sig={sig_boot:3s}) | "
            f"OA {delta_pt_oa*100:+5.2f}pp ({n_a_wins}/{n_b_wins} patches, W-p={w_p:.2e}) | McNemar chi2={mcnemar_chi2:8.1f}",
            flush=True,
        )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ci_rows).to_csv(TABLES_DIR / "table_patch_bootstrap_ci.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(TABLES_DIR / "table_paired_significance.csv", index=False)
    payload = {
        "config": {
            "n_patches": int(n_patches),
            "n_test_pixels": int(len(y_test)),
            "n_bootstrap": N_BOOT,
            "boot_seed": BOOT_SEED,
            "model_seed": 42,
        },
        "bootstrap_ci": ci_rows,
        "paired_significance": pair_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}, table_patch_bootstrap_ci.csv, table_paired_significance.csv ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
