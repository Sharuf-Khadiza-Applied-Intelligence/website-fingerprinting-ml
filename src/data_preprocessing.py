"""Load and validate the original CSV; use a common holdout split."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Website Number"
RAW_COLUMNS = [
    "First 50 Packets", "First 10 Negative Packets",
    "First 50 Positive Packets", "Sample With Zeros",
    "Sample Without Zeros",
]
THREE_FEATURES = [
    "Average Packet Size (Abs Value)",
    "Average Negative Packet Size",
    "Average Positive Packet Size",
]


def load_dataset(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. See data/README.md.")
    frame = pd.read_csv(path)
    if TARGET not in frame:
        raise ValueError(f"Missing required target column: {TARGET}")
    if frame.empty or frame[TARGET].isna().any():
        raise ValueError("Dataset must have rows and non-missing website labels.")
    return frame


def prepare_features(frame):
    """Use only statistical predictors; omit target, sequences and Sample Size.

    Missing numerical predictors are intentionally retained for train-only
    median imputation in model pipelines. Unexpected text columns are errors.
    """
    y = frame[TARGET].copy()
    X = frame.drop(columns=[TARGET, *RAW_COLUMNS, "Sample Size"], errors="ignore")
    if X.empty:
        raise ValueError("No statistical predictors remain.")
    try:
        X = X.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Unexpected non-numeric feature. Check the CSV schema.") from exc
    X = X.replace([np.inf, -np.inf], np.nan)
    missing = set(THREE_FEATURES) - set(X.columns)
    if missing:
        raise ValueError(f"Missing baseline predictors: {sorted(missing)}")
    return X, y


def split_dataset(X, y, test_size=0.2, seed=42, cv_folds=3):
    """One stratified holdout for all models, with valid class coverage."""
    if y.nunique() < 2:
        raise ValueError("At least two website classes are required.")
    if y.value_counts().min() < 2:
        raise ValueError("Each class needs at least two traces for a holdout.")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
    except ValueError as exc:
        raise ValueError("Cannot create stratified holdout; check class counts and test size.") from exc
    if set(y_train.unique()) != set(y.unique()) or set(y_test.unique()) != set(y.unique()):
        raise ValueError("Some classes are absent in one split; adjust test size or dataset.")
    if y_train.value_counts().min() < cv_folds:
        raise ValueError(f"Each training class needs at least {cv_folds} traces for CV.")
    if X_train.isna().all().any():
        cols = list(X_train.columns[X_train.isna().all()])
        raise ValueError(f"Predictors entirely missing in training: {cols}")
    return X_train, X_test, y_train, y_test
