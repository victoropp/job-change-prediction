"""Inference helpers for saved pipelines."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

from . import config
from .data_loader import load_raw_dataset
from .preprocessing import preprocess_dataframe


def load_pipeline(model_path: Path | None = None):
    """Load a persisted model pipeline."""
    model_path = model_path or (config.MODELS_DIR / config.MODEL_FILENAME)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    return joblib.load(model_path)


def predict_from_dataframe(df: pd.DataFrame, pipeline, threshold: float = 0.5) -> pd.DataFrame:
    """Generate class predictions and probabilities."""
    processed = preprocess_dataframe(df)
    
    probas = pipeline.predict_proba(processed)[:, 1] if hasattr(pipeline, "predict_proba") else None
    
    if probas is not None:
        preds = (probas >= threshold).astype(int)
    else:
        preds = pipeline.predict(processed)
        
    output = pd.DataFrame({"prediction": preds})
    if probas is not None:
        output["probability_new_job"] = probas
    return output


def save_predictions(preds: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(path, index=False)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained pipeline")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=config.RAW_DATA_DIR / "aug_test.csv",
        help="CSV file containing raw feature columns",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=config.MODELS_DIR / config.MODEL_FILENAME,
        help="Path to the saved pipeline",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=config.PROCESSED_DATA_DIR / "predictions.csv",
        help="Where to store predictions",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_df = load_raw_dataset(args.input_csv.name, raw_dir=args.input_csv.parent)
    pipeline = load_pipeline(args.model_path)
    preds = predict_from_dataframe(raw_df, pipeline)

    # Attach enrollee_id for readability if available in the raw file
    if "enrollee_id" in raw_df.columns:
        preds.insert(0, "enrollee_id", raw_df["enrollee_id"])

    dest = save_predictions(preds, args.output_csv)
    print(f"Predictions saved to {dest}")


if __name__ == "__main__":
    main()
