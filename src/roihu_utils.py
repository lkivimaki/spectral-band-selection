"""Shared Roihu HPC utilities: SLURM-safe threading, model factories, and atomic JSON I/O.

Designed for CSC Roihu shared 384-core CPU nodes and parallel SLURM job arrays:
  - Never defaults to n_jobs=-1 (which spawns 384 threads inside a 16/32-core cgroup).
  - Supports optional hyperparameter overrides (e.g. dedicated k=3 Optuna params).
  - Writes JSON atomically (same-directory .tmp + flush + fsync + os.replace).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from utils import (
    CACHE_DIR,
    DATA_ROOT,
    FIGURES_DIR,
    META_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    ROOT,
    SUBSAMPLE_SIZE,
    evaluate_model,
    load_metadata,
    load_pixel_cache,
    stratified_subsample,
)


# Original 150k/26-trial defaults (Trial 25 / Trial 14), NOT the final 300k/36-trial k=202 params.
# Kept unchanged for reproducibility because Optuna tuning scripts import these as Trial 0.
# Final k=202 params are loaded via --params-json from results/roihu/tune_k202/.
LGBM_K202_DEFAULTS: dict[str, Any] = {
    "n_estimators": 450,
    "learning_rate": 0.0367,
    "num_leaves": 208,
    "min_child_samples": 169,
    "colsample_bytree": 0.771,
    "subsample": 0.731,
}

RF_K202_DEFAULTS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 1,
    "max_features": 0.5,
}


def get_n_jobs(override: int | None = None) -> int:
    """Return explicit core count without ever falling back to n_jobs=-1 on SLURM."""
    if override is not None and int(override) > 0:
        return int(override)
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus is not None:
        return max(1, int(slurm_cpus))
    return max(1, int(os.cpu_count() or 1))


def make_lgbm(
    seed: int = RANDOM_SEED,
    n_jobs: int | None = None,
    params_override: dict[str, Any] | None = None,
) -> lgb.LGBMClassifier:
    """Build LightGBM classifier with SLURM-safe n_jobs and optional hyperparameter overrides."""
    params: dict[str, Any] = {
        "objective": "multiclass",
        "num_class": 15,
        **LGBM_K202_DEFAULTS,
        "subsample_freq": 1,
        "subsample_for_bin": 200_000,
        "class_weight": "balanced",
        "random_state": seed,
        "n_jobs": get_n_jobs(n_jobs),
        "verbose": -1,
    }
    if params_override:
        for key, value in params_override.items():
            if key in ("n_jobs", "random_state"):
                continue
            params[key] = value
        params["subsample_freq"] = 0 if float(params["subsample"]) >= 1.0 else 1

    return lgb.LGBMClassifier(**params)


def make_rf(
    seed: int = RANDOM_SEED,
    verbose: int = 0,
    n_jobs: int | None = None,
    params_override: dict[str, Any] | None = None,
) -> RandomForestClassifier:
    """Build Random Forest classifier with SLURM-safe n_jobs and optional hyperparameter overrides."""
    params: dict[str, Any] = {
        **RF_K202_DEFAULTS,
        "class_weight": "balanced",
        "random_state": seed,
        "n_jobs": get_n_jobs(n_jobs),
        "verbose": verbose,
    }
    if params_override:
        for key, value in params_override.items():
            if key in ("n_jobs", "random_state", "verbose"):
                continue
            params[key] = value

    return RandomForestClassifier(**params)


def save_json_atomic(payload: dict[str, Any], out_path: Path | str) -> None:
    """Atomically write JSON via same-directory .tmp file + flush + os.fsync + os.replace."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    encoded = json.dumps(payload, indent=2)
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def parse_band_indices(raw: str) -> list[int]:
    """Parse comma-separated band indices like '45,62,88' into a list of ints."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Expected non-empty comma-separated band indices, got: {raw!r}")
    return [int(p) for p in parts]


def resolve_band_indices(
    band_indices: str | None = None,
    bands_from_json: Path | str | None = None,
    k: int | None = None,
) -> tuple[list[int], str]:
    """Resolve band indices either from a comma string or from an Exp1/Exp2 JSON file.

    Supported JSON schemas when using ``bands_from_json`` + ``k``:
      1. Exp 1 ranking JSON (``ranked_band_indices_all_202``) -> first ``k`` bands.
      2. LGBM Beam JSON (``results_by_k[str(k)]["band_indices"]``).
      3. RF Beam JSON (``top10_per_step[f"k{k}"][0]["bands"]``).
    """
    if band_indices and bands_from_json is not None:
        raise ValueError("Specify either --band-indices or --bands-from-json, not both.")
    if band_indices:
        cols = parse_band_indices(band_indices)
        return cols, "cli_band_indices"
    if bands_from_json is None or k is None:
        raise ValueError("Provide --band-indices or both --bands-from-json and --k.")

    src_path = Path(bands_from_json)
    data = json.loads(src_path.read_text(encoding="utf-8"))
    if "ranked_band_indices_all_202" in data:
        ranked = [int(b) for b in data["ranked_band_indices_all_202"]]
        if not (1 <= k <= len(ranked)):
            raise ValueError(f"k={k} out of range for {src_path} ({len(ranked)} bands).")
        return ranked[:k], f"{src_path.name}:ranked_band_indices_all_202[:{k}]"
    if "results_by_k" in data and str(k) in data["results_by_k"]:
        cols = [int(b) for b in data["results_by_k"][str(k)]["band_indices"]]
        return cols, f"{src_path.name}:results_by_k[{k}]"
    if "top10_per_step" in data and f"k{k}" in data["top10_per_step"]:
        cols = [int(b) for b in data["top10_per_step"][f"k{k}"][0]["bands"]]
        return cols, f"{src_path.name}:top10_per_step[k{k}][0]"
    raise ValueError(f"Could not extract k={k} bands from unsupported JSON schema in {src_path}")


def load_params_override(params_json: Path | str | None, model_key: str) -> dict[str, Any] | None:
    """Load tuned hyperparameter dict from roihu_tune_k3.py, tune_hyperparameters.py, or flat JSON."""
    if params_json is None:
        return None
    data = json.loads(Path(params_json).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if "best_params" in data and isinstance(data["best_params"], dict):
            return dict(data["best_params"])
        if "best" in data and isinstance(data["best"], dict):
            model_aliases = (
                ("lgbm", "LightGBM") if model_key == "lgbm" else ("rf", "Random Forest")
            )
            for alias in model_aliases:
                entry = data["best"].get(alias)
                if isinstance(entry, dict) and isinstance(entry.get("params"), dict):
                    return dict(entry["params"])
            if isinstance(data["best"].get("params"), dict):
                return dict(data["best"]["params"])
        return dict(data)
    raise ValueError(f"Unsupported params JSON format in {params_json}")


def evaluate_model_extended(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    include_cm: bool = False,
) -> dict[str, Any]:
    """Evaluate a fitted classifier on 100% of val and test, optionally with 15x15 test CM."""
    if not include_cm:
        return evaluate_model(model, X_val, y_val, X_test, y_test)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, test_pred, labels=list(range(15)))
    return {
        "val_macro_f1": float(f1_score(y_val, val_pred, average="macro")),
        "val_oa": float(accuracy_score(y_val, val_pred)),
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro")),
        "test_oa": float(accuracy_score(y_test, test_pred)),
        "test_per_class_f1": [float(v) for v in f1_score(y_test, test_pred, average=None, labels=list(range(15)))],
        "test_confusion_matrix": cm.tolist(),
    }


__all__ = [
    "CACHE_DIR",
    "DATA_ROOT",
    "FIGURES_DIR",
    "LGBM_K202_DEFAULTS",
    "META_DIR",
    "RANDOM_SEED",
    "RESULTS_DIR",
    "RF_K202_DEFAULTS",
    "ROOT",
    "SUBSAMPLE_SIZE",
    "evaluate_model",
    "evaluate_model_extended",
    "get_n_jobs",
    "load_metadata",
    "load_params_override",
    "load_pixel_cache",
    "make_lgbm",
    "make_rf",
    "parse_band_indices",
    "resolve_band_indices",
    "save_json_atomic",
    "stratified_subsample",
]
