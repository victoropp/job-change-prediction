"""Model definitions, training loops, and evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from . import config
from .preprocessing import build_preprocess_pipeline
from .cost_optimizer import CostOptimizer


def candidate_models(random_state: int = config.RANDOM_STATE) -> Dict[str, object]:
    """Return a dictionary of model name -> estimator."""
    return {
        "log_reg": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=350,
            max_depth=12,
            min_samples_split=4,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=4,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=random_state,
        ),
        "xgboost": XGBClassifier(
            max_depth=6,
            n_estimators=400,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=3.0,  # Handle 3:1 class imbalance
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            auto_class_weights="Balanced",
            random_state=random_state,
            verbose=0,
            allow_writing_files=False,
        ),
    }


def get_hyperparameter_grids() -> Dict[str, Dict[str, list]]:
    """Return hyperparameter grids for all candidate models."""
    return {
        "log_reg": {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__solver": ["lbfgs", "liblinear"],
        },
        "random_forest": {
            "model__n_estimators": [100, 200, 350, 500],
            "model__max_depth": [8, 12, 16, None],
            "model__min_samples_split": [2, 4, 8],
        },
        "gradient_boosting": {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [3, 5, 7],
        },
        "xgboost": {
            "model__n_estimators": [200, 400, 600],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [4, 6, 8],
            "model__scale_pos_weight": [1.0, 3.0, 5.0],
        },
        "lightgbm": {
            "model__n_estimators": [200, 400, 600],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__num_leaves": [31, 63, 127],
        },
        "catboost": {
            "model__iterations": [300, 500, 700],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__depth": [4, 6, 8],
        },
    }


def compute_metrics(
    y_true: np.ndarray,
    preds: np.ndarray,
    probas: np.ndarray | None,
    cost_optimizer: CostOptimizer | None = None,
) -> Dict[str, float]:
    """
    Calculate common classification metrics including business cost.

    Args:
        y_true: True labels
        preds: Predicted labels
        probas: Predicted probabilities for positive class
        cost_optimizer: CostOptimizer instance for cost calculations

    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
    }
    if probas is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, probas)
        except ValueError:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    # Add cost-based metrics if optimizer provided
    if cost_optimizer is not None:
        normalized_cost = cost_optimizer.calculate_normalized_cost(y_true, preds)
        metrics["business_cost"] = normalized_cost

        # Find optimal threshold if probabilities available
        if probas is not None:
            optimal_threshold, optimal_metrics = cost_optimizer.find_optimal_threshold(y_true, probas)
            metrics["optimal_threshold"] = optimal_threshold
            metrics["optimal_cost"] = optimal_metrics["cost"]

    return metrics


def fit_and_evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    use_cost_optimization: bool = True,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> Tuple[str, Dict[str, Dict[str, float]], Dict[str, Pipeline], float]:
    """
    Train each candidate model and evaluate on the validation split.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        use_cost_optimization: Whether to use cost-based model selection
        fn_cost: Cost of false negatives (missing leavers)
        fp_cost: Cost of false positives (false alarms)

    Returns:
        Tuple of (best_model_name, metrics, trained_pipelines, optimal_threshold)
    """
    models = candidate_models()
    preprocessor = build_preprocess_pipeline()
    metrics: Dict[str, Dict[str, float]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    # Initialize cost optimizer if needed
    cost_optimizer = CostOptimizer(fn_cost=fn_cost, fp_cost=fp_cost) if use_cost_optimization else None
    grids = get_hyperparameter_grids()

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )
        
        if use_cost_optimization and cost_optimizer:
            print(f"  Tuning {name} with cost optimization...")
            scorer = cost_optimizer.make_scorer()
            param_grid = grids.get(name, {})
            if param_grid:
                search = GridSearchCV(
                    pipeline, 
                    param_grid, 
                    scoring=scorer, 
                    cv=3, 
                    n_jobs=1,
                    verbose=1
                )
                search.fit(X_train, y_train)
                pipeline = search.best_estimator_
            else:
                pipeline.fit(X_train, y_train)
        else:
            pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_val)
        probas = pipeline.predict_proba(X_val)[:, 1] if hasattr(pipeline, "predict_proba") else None
        metrics[name] = compute_metrics(y_val, preds, probas, cost_optimizer)
        trained_pipelines[name] = pipeline

    best_model_name = _select_best_model(metrics, use_cost_optimization)

    # Get optimal threshold for best model
    optimal_threshold = 0.5  # default
    if use_cost_optimization and best_model_name in metrics:
        optimal_threshold = metrics[best_model_name].get("optimal_threshold", 0.5)

    return best_model_name, metrics, trained_pipelines, optimal_threshold


def _select_best_model(metrics: Dict[str, Dict[str, float]], use_cost: bool = True) -> str:
    """
    Choose the best model based on cost or traditional metrics.

    Args:
        metrics: Dictionary of model metrics
        use_cost: If True, select by lowest business cost; else use ROC-AUC/F1

    Returns:
        Name of best model
    """
    def score(entry: Dict[str, float]) -> float:
        if use_cost and "optimal_cost" in entry:
            # Return negative cost (lower cost is better, but max returns highest)
            return -entry["optimal_cost"]
        elif entry.get("roc_auc") is not None:
            return entry["roc_auc"]
        return entry.get("f1", 0.0)

    return max(metrics.items(), key=lambda item: score(item[1]))[0]


def save_pipeline(pipeline: Pipeline, destination: Path | None = None) -> Path:
    """Persist the trained pipeline."""
    destination = destination or (config.MODELS_DIR / config.MODEL_FILENAME)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    return destination


def save_metrics(
    metrics: Dict[str, Dict[str, float]],
    best_model: str,
    optimal_threshold: float = 0.5,
    destination: Path | None = None,
) -> Path:
    """
    Write metrics to JSON for quick inspection.

    Args:
        metrics: Dictionary of model metrics
        best_model: Name of best performing model
        optimal_threshold: Optimal classification threshold
        destination: Path to save metrics file

    Returns:
        Path where metrics were saved
    """
    destination = destination or (config.MODELS_DIR / config.METRICS_FILENAME)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_model": best_model,
        "optimal_threshold": optimal_threshold,
        "metrics": metrics
    }
    destination.write_text(json.dumps(payload, indent=2))
    return destination


def build_classification_report(y_true: np.ndarray, preds: np.ndarray) -> str:
    """Generate a text classification report with confusion matrix."""
    report = classification_report(y_true, preds, digits=3, zero_division=0)
    matrix = confusion_matrix(y_true, preds)
    return f"{report}\nConfusion Matrix:\n{matrix}"
