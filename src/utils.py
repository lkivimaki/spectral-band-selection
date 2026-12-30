"""Shared paths, data loading, model factories, and evaluation helpers.

Centralizes all repeated boilerplate so each experiment script (exp1, exp2, exp4)
stays short, clean, and easy to read top-to-bottom.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit


# --- Shared Project Directories ---
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "enmap_eurocrops"
CACHE_DIR = ROOT / "data" / "pixel_cache"
META_DIR = ROOT / "metadata"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# --- Shared Experiment Defaults ---
RANDOM_SEED = 42
SUBSAMPLE_SIZE = 300_000


def load_metadata() -> tuple[pd.DataFrame, list[dict]]:
    """Load official 202-band wavelength/FWHM/detector table and 15-class EuroCrops metadata."""
    det_path = META_DIR / "enmap_bands_with_detector.csv"
    bands_df = pd.read_csv(det_path if det_path.exists() else (META_DIR / "enmap_bands_remapped.csv"))
    classes_meta = json.loads((META_DIR / "eurocrops_15_classes.json").read_text(encoding="utf-8"))
    return bands_df, classes_meta


def load_pixel_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load cached valid pixel splits (X_train, y_train, X_val, y_val, X_test, y_test)."""
    with np.load(CACHE_DIR / "train.npz") as tr:
        X_train, y_train = tr["X"], tr["y"]
    with np.load(CACHE_DIR / "val.npz") as va:
        X_val, y_val = va["X"], va["y"]
    with np.load(CACHE_DIR / "test.npz") as te:
        X_test, y_test = te["X"], te["y"]
    return X_train, y_train, X_val, y_val, X_test, y_test


def stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int = SUBSAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a reproducible stratified subsample preserving exact 15-class proportions."""
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
    idx, _ = next(sss.split(X, y))
    return X[idx], y[idx]


# Original 150k/26-trial defaults (Trial 25 / Trial 14), NOT the final 300k/36-trial k=202 params.
# Kept unchanged for reproducibility; final k=202 runs load results/roihu/tune_k202/ via --params-json.
def make_lgbm(seed: int = RANDOM_SEED) -> lgb.LGBMClassifier:
    """Optuna-tuned LightGBM classifier (Trial 25, val F1=0.5003) used across Experiments 1-5."""
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=15,
        n_estimators=450,
        learning_rate=0.0367,
        num_leaves=208,
        min_child_samples=169,
        colsample_bytree=0.771,
        subsample=0.731,
        subsample_freq=1,
        subsample_for_bin=200_000,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def make_rf(seed: int = RANDOM_SEED, verbose: int = 0) -> RandomForestClassifier:
    """Optuna-tuned Random Forest classifier (Trial 14, val F1=0.4408) used across Experiments 1-5."""
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        max_features=0.5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=verbose,
    )


def evaluate_model(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate a fitted classifier on 100% of validation and test pixels."""
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    return {
        "val_macro_f1": float(f1_score(y_val, val_pred, average="macro")),
        "val_oa": float(accuracy_score(y_val, val_pred)),
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro")),
        "test_oa": float(accuracy_score(y_test, test_pred)),
        "test_per_class_f1": [float(v) for v in f1_score(y_test, test_pred, average=None, labels=list(range(15)))],
    }
