"""Feature engineering and preprocessing pipeline."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def _parse_experience(value: object) -> Optional[float]:
    """Convert experience strings such as '>20' or '<1' to numeric values."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text.startswith(">"):
        return float(text[1:]) + 1.0
    if text.startswith("<"):
        return 0.0
    try:
        return float(int(text))
    except ValueError:
        return np.nan


def _parse_company_size(value: object) -> Optional[float]:
    """Convert company size ranges to ordered buckets."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    ordered = [
        "<10",
        "10/49",
        "50-99",
        "100-500",
        "500-999",
        "1000-4999",
        "5000-9999",
        ">10000",
    ]
    mapping = {name: idx for idx, name in enumerate(ordered)}
    return float(mapping.get(text, np.nan))


def _parse_last_new_job(value: object) -> Optional[float]:
    """Encode 'last_new_job' categories into ordered numeric values."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    mapping = {"never": 0, ">4": 5}
    if text in mapping:
        return float(mapping[text])
    try:
        return float(int(text))
    except ValueError:
        return np.nan


def engineer_features(df: pd.DataFrame, add_advanced_features: bool = True) -> pd.DataFrame:
    """
    Add numeric versions of ordinal columns and optionally advanced features.

    Args:
        df: Input dataframe
        add_advanced_features: Whether to add interaction and missing indicator features

    Returns:
        Dataframe with engineered features
    """
    data = df.copy()

    # Ordinal feature engineering (existing)
    data["experience_years"] = data.get("experience").apply(_parse_experience)
    data["company_size_bucket"] = data.get("company_size").apply(_parse_company_size)
    data["last_new_job_int"] = data.get("last_new_job").apply(_parse_last_new_job)

    if add_advanced_features:
        # Missing indicator features for high-missingness columns
        for col in ["company_type", "company_size", "gender", "major_discipline"]:
            if col in data.columns:
                data[f"{col}_missing"] = data[col].isna().astype(int)

        # Interaction features
        if "training_hours" in data.columns and "experience_years" in data.columns:
            # Training intensity: hours per year of experience
            data["training_per_experience"] = data["training_hours"] / (data["experience_years"] + 1)

        if "city_development_index" in data.columns and "experience_years" in data.columns:
            # Career progression indicator
            data["career_development"] = data["city_development_index"] * data["experience_years"]

        if "training_hours" in data.columns and "last_new_job_int" in data.columns:
            # Recent training intensity
            data["recent_training_activity"] = data["training_hours"] / (data["last_new_job_int"] + 1)

        # Binned continuous features for non-linear relationships
        if "training_hours" in data.columns:
            data["training_hours_bin"] = pd.cut(
                data["training_hours"],
                bins=[0, 20, 50, 100, 200, float("inf")],
                labels=["very_low", "low", "medium", "high", "very_high"]
            ).astype(str)

    # Drop high-cardinality identifier
    data = data.drop(columns=["enrollee_id"], errors="ignore")
    # Remove raw ordinal text fields once numeric counterparts are created
    data = data.drop(columns=config.ORDINAL_FEATURES, errors="ignore")

    if config.TARGET in data.columns:
        data[config.TARGET] = data[config.TARGET].astype(int)

    return data


def build_preprocess_pipeline(
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Create a ColumnTransformer that handles scaling and one-hot encoding."""
    numeric_features = numeric_features or (config.NUMERIC_FEATURES + config.ENGINEERED_NUMERIC)
    categorical_features = categorical_features or config.CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,  # scikit-learn >=1.2 uses sparse_output
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Public helper to apply feature engineering."""
    return engineer_features(df)
