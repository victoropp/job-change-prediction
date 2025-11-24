"""Generate SHAP and threshold visuals for sharing."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_curve

from . import config
from .data_loader import load_raw_dataset, split_dataset
from .predict import load_pipeline
from .preprocessing import preprocess_dataframe


def ensure_reports_dir() -> Path:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return config.REPORTS_DIR


def load_data_and_model():
    raw_train = load_raw_dataset("aug_train.csv")
    processed = preprocess_dataframe(raw_train)
    X_train, X_val, y_train, y_val = split_dataset(processed)
    pipeline = load_pipeline()
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    return X_val, y_val, preprocess, model


def shap_summary_plots(model, preprocess, X_val, reports_dir: Path, sample_size: int = 1000) -> None:
    transformed = preprocess.transform(X_val)
    feature_names = preprocess.get_feature_names_out()
    n = min(sample_size, transformed.shape[0])
    idx = np.random.choice(transformed.shape[0], n, replace=False)
    sample = transformed[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, sample, feature_names=feature_names, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary_bar.png", dpi=250)
    plt.close()

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary_beeswarm.png", dpi=250)
    plt.close()


def threshold_curve(pipeline, X_val, y_val, reports_dir: Path) -> None:
    probas = pipeline.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, probas)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = np.argmax(f1)
    best = {
        "best_threshold": float(thresholds[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
    }

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label="PR curve")
    ax.scatter(recall[best_idx], precision[best_idx], color="red", zorder=5, label="Best F1")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve with Best Threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "pr_curve_threshold.png", dpi=250)
    plt.close(fig)

    (reports_dir / "threshold_selection.json").write_text(json.dumps(best, indent=2))


def target_distribution(raw_train: pd.DataFrame, reports_dir: Path) -> None:
    if "target" not in raw_train.columns:
        return
    dist = raw_train["target"].value_counts(normalize=True).reset_index()
    dist.columns = ["target", "share"]
    fig, ax = plt.subplots(figsize=(4, 4))
    colors = ["#1d4ed8", "#10b981"]
    ax.bar(dist["target"].astype(str), dist["share"], color=colors[: len(dist)])
    for idx, row in dist.iterrows():
        ax.text(idx, row["share"] + 0.01, f"{row['share']*100:.1f}%", ha="center", va="bottom")
    ax.set_ylim(0, 1.05)
    ax.set_title("Target Balance")
    ax.set_ylabel("Share")
    fig.tight_layout()
    fig.savefig(reports_dir / "target_distribution.png", dpi=250)
    plt.close(fig)


def main() -> None:
    reports_dir = ensure_reports_dir()
    raw_train = load_raw_dataset("aug_train.csv")
    X_val, y_val, preprocess, model = load_data_and_model()

    shap_summary_plots(model, preprocess, X_val, reports_dir)
    threshold_curve(load_pipeline(), X_val, y_val, reports_dir)
    target_distribution(raw_train, reports_dir)


if __name__ == "__main__":
    main()
