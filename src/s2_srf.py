"""Official ESA Sentinel-2A Spectral Response Function (SRF) projection from EnMAP.

Source metadata:
  - ESA Copernicus Sentinel-2 Spectral Response Functions v4.0 (2024)
    Document code: COPE-GSEG-EOPG-TN-15-0007 (Issue 4.0)
    Extracted sheet: "Spectral Responses (S2A)" (1 nm grid, 300-2600 nm)
    Saved as: metadata/sentinel2a_srf_v4.csv

Projection method:
  - Routes each Sentinel-2A band strictly to its native EnMAP detector to avoid
    double-counting or radiometric mixing across EnMAP's 902-993 nm overlap zone:
      * CWL <  990 nm (B1-B9):  pure EnMAP VNIR detector (91 bands, 418.24-993.08 nm)
      * CWL >= 990 nm (B12):    pure EnMAP SWIR detector (111 bands, 902.26-2445.53 nm)
  - Verifies continuous EnMAP spectral coverage across each S2 band's SRF passband
    (rejects any band with > 1.0% SRF area in missing EnMAP water-absorption gaps or
    beyond EnMAP's spectral limits, automatically rejecting B10 [0%] and B11 [19.4%]
    while keeping B1 [99.86%] and B2-B9, B12 [100.00%]).
  - Evaluates the exact 1 nm integral of each Sentinel-2A band's tabulated SRF
    R_b(lambda) against the piecewise-linearly interpolated EnMAP spectrum:
        r_hat_b = sum_k R_b(lambda_k) * r_lin(lambda_k) / sum_k R_b(lambda_k)
                = sum_i W[i, b] * E_i
    Because linear interpolation is linear in the EnMAP reflectances E_i, this
    pre-collapses into an exact (202, k) projection matrix W whose columns sum to
    1.0 and preserve each ESA S2A band's barycentre wavelength.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils import META_DIR, load_metadata


DEFAULT_S2A_SRF_CSV = META_DIR / "sentinel2a_srf_v4.csv"
SRF_SOURCE_DOC = "ESA COPE-GSEG-EOPG-TN-15-0007 v4.0 (2024), Spectral Responses (S2A)"
PROJECTION_CHUNK_SIZE = 250_000
ENMAP_GAP_THRESHOLD_NM = 30.0
MAX_UNCOVERED_SRF_FRAC = 0.01  # Reject bands losing > 1% of SRF area (e.g. B10, B11)

S2_SRF_PRESETS: dict[str, dict[str, Any]] = {
    # k=3 Exp 2.2 baselines
    "s2_srf_rgb": {
        "label": "Sentinel-2A SRF RGB (B2/B3/B4)",
        "short_label": "Sentinel-2A\nSRF RGB",
        "bands": ["B2", "B3", "B4"],
    },
    "s2_srf_cir": {
        "label": "Sentinel-2A SRF CIR (B3/B4/B8)",
        "short_label": "Sentinel-2A\nSRF CIR",
        "bands": ["B3", "B4", "B8"],
    },
    "s2_srf_re": {
        "label": "Sentinel-2A SRF RE (B5/B6/B8A)",
        "short_label": "Sentinel-2A\nSRF RE",
        "bands": ["B5", "B6", "B8A"],
    },
    # Full intact multi-band Sentinel-2A baselines (excluding gap-broken B10/B11)
    "s2_srf_vnir8": {
        "label": "Sentinel-2A SRF 8-Band VNIR (B2-B8A)",
        "short_label": "S2A SRF\n8-Band VNIR",
        "bands": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A"],
    },
    "s2_srf_land9": {
        "label": "Sentinel-2A SRF 9-Band L2A Land (B2-B8A, B12)",
        "short_label": "S2A SRF\n9-Band Land",
        "bands": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B12"],
    },
    "s2_srf_all11": {
        "label": "Sentinel-2A SRF 11-Band All-Intact (B1-B9, B12)",
        "short_label": "S2A SRF\n11-Band Intact",
        "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B12"],
    },
}


def resolve_s2_bands(preset: str | None = None, s2_bands: str | None = None) -> tuple[list[str], str]:
    """Resolve Sentinel-2 band list from a preset key or comma-separated string."""
    if preset and s2_bands:
        raise ValueError("Specify either --s2-preset or --s2-bands, not both.")
    if preset:
        key = preset.strip().lower()
        if key not in S2_SRF_PRESETS:
            raise ValueError(f"Unknown --s2-preset {preset!r}. Choose from: {sorted(S2_SRF_PRESETS)}")
        return list(S2_SRF_PRESETS[key]["bands"]), key
    if s2_bands:
        parsed = [b.strip().upper() for b in s2_bands.split(",") if b.strip()]
        if not parsed:
            raise ValueError(f"Empty --s2-bands: {s2_bands!r}")
        return parsed, "custom"
    raise ValueError("Provide either --s2-preset or --s2-bands.")


def load_s2a_srf(srf_csv: Path | str = DEFAULT_S2A_SRF_CSV) -> pd.DataFrame:
    """Load official 1 nm tabulated ESA Sentinel-2A SRF CSV."""
    path = Path(srf_csv)
    if not path.exists():
        raise FileNotFoundError(f"Sentinel-2A SRF table not found: {path}")
    return pd.read_csv(path)


def _continuous_intervals(wls: np.ndarray, gap_nm: float = ENMAP_GAP_THRESHOLD_NM) -> list[tuple[float, float]]:
    splits = np.where(np.diff(wls) > gap_nm)[0] + 1
    chunks = np.split(wls, splits)
    return [(float(c[0]), float(c[-1])) for c in chunks]


def build_s2_srf_matrix(
    bands_df: pd.DataFrame,
    s2_bands: list[str],
    srf_csv: Path | str = DEFAULT_S2A_SRF_CSV,
    vnir_only: bool | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build (202, len(s2_bands)) normalized ESA Sentinel-2A SRF projection matrix W.

    When ``vnir_only`` is None (default), each S2 band is routed strictly to its native
    EnMAP detector (VNIR for CWL < 990 nm, SWIR for CWL >= 990 nm) with continuous
    coverage validation. Setting ``vnir_only=True`` enforces VNIR-only for all bands.
    """
    if "detector" not in bands_df.columns:
        raise ValueError("bands_df must contain 'detector' column (use enmap_bands_with_detector.csv).")

    srf_df = load_s2a_srf(srf_csv)
    swl = srf_df["wavelength_nm"].to_numpy(dtype=np.float64)

    det_tables: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]] = {}
    for det in ("VNIR", "SWIR"):
        sub = bands_df[bands_df["detector"] == det].sort_values("center_nm")
        orig_idx = sub["idx"].to_numpy(dtype=np.int64)
        ewl = sub["center_nm"].to_numpy(dtype=np.float64)
        det_tables[det] = (orig_idx, ewl, _continuous_intervals(ewl))

    W = np.zeros((len(bands_df), len(s2_bands)), dtype=np.float32)
    meta: list[dict[str, Any]] = []

    for col, band_name in enumerate(s2_bands):
        if band_name not in srf_df.columns:
            raise ValueError(f"Band {band_name!r} not found in {srf_csv}. Available: {list(srf_df.columns[1:])}")
        r = srf_df[band_name].to_numpy(dtype=np.float64)
        nz = np.where(r > 0.0)[0]
        if len(nz) == 0:
            raise ValueError(f"Band {band_name!r} has all-zero SRF.")

        esa_cwl = float((swl[nz] * r[nz]).sum() / r[nz].sum())
        half_max_wl = swl[r >= 0.5 * r.max()]
        esa_fwhm = float(half_max_wl[-1] - half_max_wl[0]) if len(half_max_wl) >= 2 else 0.0
        span_min, span_max = float(swl[nz[0]]), float(swl[nz[-1]])

        det_name = "VNIR" if (vnir_only is True or esa_cwl < 990.0) else "SWIR"
        allowed_orig_idx, ewl, intervals = det_tables[det_name]

        # Check which 1 nm SRF points lie inside continuous EnMAP detector intervals (no gaps).
        lam_nz = swl[nz]
        r_nz = r[nz]
        covered_mask = np.zeros(len(nz), dtype=bool)
        for lo, hi in intervals:
            covered_mask |= (lam_nz >= lo) & (lam_nz <= hi)

        covered_frac = float(r_nz[covered_mask].sum() / r_nz.sum())
        uncovered_frac = 1.0 - covered_frac
        if uncovered_frac > MAX_UNCOVERED_SRF_FRAC:
            raise ValueError(
                f"Band {band_name} (CWL={esa_cwl:.1f} nm, span=[{span_min:.0f}, {span_max:.0f}] nm) "
                f"has {uncovered_frac * 100:.2f}% of its SRF area outside continuous EnMAP {det_name} "
                f"coverage ({intervals}), exceeding {MAX_UNCOVERED_SRF_FRAC * 100:.1f}% limit."
            )

        # Exact 1 nm integral of covered R_b(lambda) against piecewise-linear EnMAP spectrum.
        w_allowed = np.zeros(len(ewl), dtype=np.float64)
        for lam, val in zip(lam_nz[covered_mask], r_nz[covered_mask]):
            i = int(np.searchsorted(ewl, lam, side="right")) - 1
            i = max(0, min(len(ewl) - 2, i))
            # Guard against ever interpolating across a water-absorption gap.
            if ewl[i + 1] - ewl[i] > ENMAP_GAP_THRESHOLD_NM:
                raise RuntimeError(f"Attempted to interpolate across EnMAP gap at {lam} nm for {band_name}.")
            t = (lam - ewl[i]) / (ewl[i + 1] - ewl[i])
            w_allowed[i] += val * (1.0 - t)
            w_allowed[i + 1] += val * t

        w_sum = float(w_allowed.sum())
        if w_sum <= 0.0:
            raise RuntimeError(f"Zero total SRF weight for band {band_name!r}.")
        w_allowed /= w_sum

        W[allowed_orig_idx, col] = w_allowed.astype(np.float32)

        eff_cwl = float((ewl * w_allowed).sum())
        contrib_local = np.where(w_allowed > 1e-4)[0]
        contrib_orig = [int(allowed_orig_idx[j]) for j in contrib_local]
        contrib_wls = [float(ewl[j]) for j in contrib_local]

        meta.append({
            "s2_band": band_name,
            "srf_source": SRF_SOURCE_DOC,
            "esa_cwl_nm": round(esa_cwl, 3),
            "effective_cwl_nm": round(eff_cwl, 3),
            "esa_fwhm_nm": round(esa_fwhm, 2),
            "srf_nonzero_span_nm": [span_min, span_max],
            "srf_covered_pct": round(covered_frac * 100.0, 3),
            "enmap_detector": det_name,
            "n_contributing_enmap_bands": len(contrib_orig),
            "enmap_band_indices": contrib_orig,
            "enmap_wavelength_span_nm": [round(contrib_wls[0], 3), round(contrib_wls[-1], 3)],
            "weight_sum_f32": round(float(W[:, col].sum()), 7),
        })

    return W, meta


def project_in_chunks(X: np.ndarray, W: np.ndarray, chunk_size: int = PROJECTION_CHUNK_SIZE) -> np.ndarray:
    """Compute X @ W in float32 chunks to avoid materializing a full float32 copy of X."""
    n_rows = X.shape[0]
    W_f32 = W.astype(np.float32, copy=False)
    out = np.empty((n_rows, W_f32.shape[1]), dtype=np.float32)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        out[start:end] = X[start:end].astype(np.float32, copy=False) @ W_f32
    return out


def main() -> None:
    bands_df, _ = load_metadata()
    print(f"=== ESA Sentinel-2A SRF Projection Verification ({SRF_SOURCE_DOC}) ===")
    for key, cfg in S2_SRF_PRESETS.items():
        W, meta = build_s2_srf_matrix(bands_df, cfg["bands"])
        print(f"\n[{key}] {cfg['label']} | W.shape={W.shape}")
        for m in meta:
            print(
                f"  {m['s2_band']:3s} ({m['enmap_detector']}): ESA CWL={m['esa_cwl_nm']:7.2f} nm | "
                f"Eff CWL={m['effective_cwl_nm']:7.2f} nm | FWHM={m['esa_fwhm_nm']:5.1f} nm | "
                f"cov={m['srf_covered_pct']:6.2f}% | {m['n_contributing_enmap_bands']:2d} bands "
                f"[{m['enmap_wavelength_span_nm'][0]:.1f}..{m['enmap_wavelength_span_nm'][1]:.1f} nm] | "
                f"sum(W)={m['weight_sum_f32']:.7f}"
            )


if __name__ == "__main__":
    main()
