"""Generate visual artifacts for sharing (confusion matrix, ROC/PR curves, feature importance)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)

from . import config
from .data_loader import load_raw_dataset, split_dataset
from .predict import load_pipeline
from .preprocessing import preprocess_dataframe


def _ensure_reports_dir() -> Path:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return config.REPORTS_DIR


def _load_validation_split() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    raw_train = load_raw_dataset("aug_train.csv")
    processed = preprocess_dataframe(raw_train)
    return split_dataset(processed)


def _predict_with_proba(pipeline, X_val: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray | None]:
    preds = pipeline.predict(X_val)
    probas = pipeline.predict_proba(X_val)[:, 1] if hasattr(pipeline, "predict_proba") else None
    return preds, probas


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, dest: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix - Validation")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)
    return dest


def plot_roc(y_true: np.ndarray, probas: np.ndarray | None, dest: Path) -> Path | None:
    if probas is None:
        return None
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, probas, ax=ax)
    ax.set_title("ROC Curve - Validation")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)
    return dest


def plot_pr(y_true: np.ndarray, probas: np.ndarray | None, dest: Path) -> Path | None:
    if probas is None:
        return None
    precision, recall, _ = precision_recall_curve(y_true, probas)
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay(precision=precision, recall=recall).plot(ax=ax)
    ax.set_title("Precision-Recall Curve - Validation")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)
    return dest


def plot_feature_importance(
    pipeline,
    dest: Path,
    top_n: int = 20,
) -> Path | None:
    model = pipeline.named_steps.get("model")
    preprocess = pipeline.named_steps.get("preprocess")
    if model is None or preprocess is None:
        return None
    if not hasattr(model, "feature_importances_"):
        return None

    try:
        feature_names = preprocess.get_feature_names_out()
    except AttributeError:
        feature_names = [f"feat_{i}" for i in range(len(model.feature_importances_))]

    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:top_n]
    top_names = np.array(feature_names)[order]
    top_scores = importances[order]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=top_scores, y=top_names, palette="crest", ax=ax)
    ax.set_title("Feature Importance (XGBoost)")
    ax.set_xlabel("Gain")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)
    return dest


def save_classification_report(y_true: np.ndarray, y_pred: np.ndarray, dest: Path) -> Path:
    text = classification_report(y_true, y_pred, digits=3, zero_division=0)
    dest.write_text(text)
    return dest


def main() -> None:
    reports_dir = _ensure_reports_dir()
    X_train, X_val, y_train, y_val = _load_validation_split()
    pipeline = load_pipeline()
    y_pred, probas = _predict_with_proba(pipeline, X_val)

    # Metrics
    metrics = {
        "roc_auc": roc_auc_score(y_val, probas) if probas is not None else None,
    }
    (reports_dir / "metrics.json").write_text(pd.Series(metrics).to_json(indent=2))

    # Plots
    plot_confusion_matrix(y_val, y_pred, reports_dir / "confusion_matrix.png")
    plot_roc(y_val, probas, reports_dir / "roc_curve.png")
    plot_pr(y_val, probas, reports_dir / "pr_curve.png")
    plot_feature_importance(pipeline, reports_dir / "feature_importance.png", top_n=20)
    save_classification_report(y_val, y_pred, reports_dir / "classification_report.txt")


if __name__ == "__main__":
    main()
