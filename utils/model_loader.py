"""Centralized model and data loading with caching."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
import streamlit as st
import shap


# Paths relative to utils directory (utils is in project root)
BASE_DIR = Path(__file__).parent.parent  # Go up from utils/ to project root
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"


@st.cache_resource
def load_model():
    """Load the trained model pipeline with caching."""
    model_path = MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        st.error(f"Model file not found at {model_path}")
        st.stop()

    model = joblib.load(model_path)
    return model


@st.cache_data
def load_metrics() -> Dict[str, Any]:
    """Load model metrics from JSON file."""
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        st.warning(f"Metrics file not found at {metrics_path}")
        return {}

    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return metrics


@st.cache_data
def load_threshold() -> Dict[str, Any]:
    """Load optimal threshold information."""
    threshold_path = REPORTS_DIR / "threshold_selection.json"
    if not threshold_path.exists():
        st.warning(f"Threshold file not found at {threshold_path}")
        return {"optimal_threshold": 0.5, "optimal_f1": 0.0}

    with open(threshold_path, "r") as f:
        threshold_data = json.load(f)
    return threshold_data


@st.cache_data
def load_data(sample_size: int = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test datasets with optional sampling.

    Args:
        sample_size: Number of rows to sample (None = load all)

    Returns:
        Tuple of (train_df, test_df)
    """
    train_path = DATA_DIR / "raw" / "aug_train.csv"
    test_path = DATA_DIR / "raw" / "aug_test.csv"

    if not train_path.exists():
        st.error(f"Training data not found at {train_path}")
        st.stop()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if test_path.exists() else None

    # Sample if requested
    if sample_size and sample_size < len(train_df):
        train_df = train_df.sample(n=sample_size, random_state=42)

    return train_df, test_df


@st.cache_resource
def get_shap_explainer(_model):
    """Initialize SHAP explainer with caching.

    Args:
        _model: The trained model pipeline (prefix with _ to avoid hashing)

    Returns:
        SHAP TreeExplainer instance
    """
    try:
        # Get the actual model from the pipeline (last step)
        if hasattr(_model, "named_steps"):
            actual_model = _model.named_steps["model"]
        else:
            actual_model = _model

        # Create explainer
        explainer = shap.TreeExplainer(actual_model)
        return explainer
    except Exception as e:
        st.warning(f"Could not initialize SHAP explainer: {e}")
        return None


@st.cache_data
def load_sample_for_shap(n_samples: int = 100) -> pd.DataFrame:
    """Load a small sample of processed data for SHAP background.

    Args:
        n_samples: Number of samples to load

    Returns:
        DataFrame with processed features
    """
    train_df, _ = load_data()
    sample = train_df.sample(n=min(n_samples, len(train_df)), random_state=42)

    # Drop target and ID columns
    if "target" in sample.columns:
        sample = sample.drop("target", axis=1)
    if "enrollee_id" in sample.columns:
        sample = sample.drop("enrollee_id", axis=1)

    return sample


@st.cache_data
def get_feature_names() -> list:
    """Get list of feature names from the model pipeline."""
    model = load_model()

    # Try to extract feature names from preprocessor
    try:
        if hasattr(model, "named_steps") and "preprocess" in model.named_steps:
            preprocessor = model.named_steps["preprocess"]
            feature_names = preprocessor.get_feature_names_out()
            return list(feature_names)
    except:
        pass

    # Fallback: Load data and get column names
    train_df, _ = load_data(sample_size=10)
    columns = [col for col in train_df.columns if col not in ["target", "enrollee_id"]]
    return columns


@st.cache_data
def load_validation_report() -> str:
    """Load validation report text."""
    report_path = MODELS_DIR / "validation_report.txt"
    if not report_path.exists():
        return "Validation report not available."

    with open(report_path, "r") as f:
        return f.read()
