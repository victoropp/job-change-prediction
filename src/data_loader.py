"""Data loading and splitting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw_dataset(filename: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load a raw CSV from the data/raw directory."""
    raw_dir = raw_dir or config.RAW_DATA_DIR
    path = raw_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def load_train_and_test(raw_dir: Path | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load Kaggle aug_train.csv and aug_test.csv."""
    raw_dir = raw_dir or config.RAW_DATA_DIR
    train_df = load_raw_dataset("aug_train.csv", raw_dir=raw_dir)
    test_df = load_raw_dataset("aug_test.csv", raw_dir=raw_dir)
    return train_df, test_df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into stratified train/validation folds."""
    if config.TARGET not in df.columns:
        raise ValueError(f"Expected target column '{config.TARGET}' in dataframe")
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def save_processed(df: pd.DataFrame, filename: str, processed_dir: Path | None = None) -> Path:
    """Persist processed data into data/processed."""
    processed_dir = processed_dir or config.PROCESSED_DATA_DIR
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / filename
    df.to_csv(path, index=False)
    return path
