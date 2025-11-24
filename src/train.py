"""CLI for training and evaluating job change prediction models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import config
from .cost_optimizer import CostOptimizer
from .data_loader import load_raw_dataset, split_dataset
from .modeling import (
    build_classification_report,
    compute_metrics,
    fit_and_evaluate_models,
    save_metrics,
    save_pipeline,
)
from .preprocessing import preprocess_dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train models for job change prediction")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=config.RAW_DATA_DIR,
        help="Directory containing aug_train.csv",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=config.TEST_SIZE,
        help="Validation split size (fraction)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=config.RANDOM_STATE,
        help="Random state for reproducibility",
    )
    parser.add_argument(
        "--use-cost-optimization",
        action="store_true",
        default=True,
        help="Use cost-based model selection",
    )
    parser.add_argument(
        "--fn-cost",
        type=float,
        default=5.0,
        help="Cost of false negatives (missing a leaver)",
    )
    parser.add_argument(
        "--fp-cost",
        type=float,
        default=1.0,
        help="Cost of false positives (false alarm)",
    )
    parser.add_argument(
        "--use-cv",
        action="store_true",
        default=False,
        help="Use cross-validation for model evaluation",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("JOB CHANGE PREDICTION - MODEL TRAINING")
    print("=" * 80)
    print(f"Cost optimization: {'ENABLED' if args.use_cost_optimization else 'DISABLED'}")
    if args.use_cost_optimization:
        print(f"  FN cost (missing leaver): {args.fn_cost}")
        print(f"  FP cost (false alarm): {args.fp_cost}")
        print(f"  Cost ratio: {args.fn_cost}:{args.fp_cost}")
    print(f"Cross-validation: {'ENABLED' if args.use_cv else 'DISABLED'}")
    if args.use_cv:
        print(f"  Number of folds: {args.cv_folds}")
    print("=" * 80)

    # Load and preprocess data
    print("\n[1/4] Loading and preprocessing data...")
    raw_train = load_raw_dataset("aug_train.csv", raw_dir=args.raw_dir)
    processed = preprocess_dataframe(raw_train)
    print(f"  Dataset shape: {processed.shape}")
    print(f"  Target distribution: {processed['target'].value_counts().to_dict()}")

    # Split data
    print("\n[2/4] Splitting data...")
    X_train, X_val, y_train, y_val = split_dataset(
        processed,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Validation set: {X_val.shape[0]} samples")

    # Train and evaluate models
    print("\n[3/4] Training and evaluating models...")
    if args.use_cv:
        print(f"  Using {args.cv_folds}-fold cross-validation")
        # TODO: Implement cross-validation logic
        # For now, fall back to simple train/val split
        print("  Note: Cross-validation not yet fully implemented, using train/val split")

    best_name, metrics, pipelines, optimal_threshold = fit_and_evaluate_models(
        X_train,
        y_train,
        X_val,
        y_val,
        use_cost_optimization=args.use_cost_optimization,
        fn_cost=args.fn_cost,
        fp_cost=args.fp_cost,
    )
    best_pipeline = pipelines[best_name]

    # Display results
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    for model_name, model_metrics in metrics.items():
        is_best = " ★ SELECTED" if model_name == best_name else ""
        print(f"\n{model_name.upper()}{is_best}")
        print(f"  ROC-AUC:    {model_metrics.get('roc_auc', 0):.4f}")
        print(f"  Precision:  {model_metrics.get('precision', 0):.4f}")
        print(f"  Recall:     {model_metrics.get('recall', 0):.4f}")
        print(f"  F1 Score:   {model_metrics.get('f1', 0):.4f}")
        if 'business_cost' in model_metrics:
            print(f"  Bus. Cost:  {model_metrics['business_cost']:.4f}")
        if 'optimal_threshold' in model_metrics:
            print(f"  Opt. Threshold: {model_metrics['optimal_threshold']:.4f}")
            print(f"  Opt. Cost:      {model_metrics['optimal_cost']:.4f}")

    # Save artifacts
    print("\n[4/4] Saving artifacts...")
    model_path = save_pipeline(best_pipeline)
    metrics_path = save_metrics(metrics, best_model=best_name, optimal_threshold=optimal_threshold)

    report_text = build_classification_report(y_val, best_pipeline.predict(X_val))
    report_path = config.MODELS_DIR / "validation_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text)

    # Save optimal threshold separately for easy access
    threshold_path = config.MODELS_DIR / "optimal_threshold.json"
    threshold_data = {
        "threshold": optimal_threshold,
        "best_model": best_name,
        "fn_cost": args.fn_cost,
        "fp_cost": args.fp_cost,
    }
    threshold_path.write_text(json.dumps(threshold_data, indent=2))

    print(f"  ✓ Model saved to: {model_path}")
    print(f"  ✓ Metrics saved to: {metrics_path}")
    print(f"  ✓ Validation report saved to: {report_path}")
    print(f"  ✓ Optimal threshold saved to: {threshold_path}")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"Best Model: {best_name}")
    print(f"Optimal Threshold: {optimal_threshold:.4f}")
    if args.use_cost_optimization:
        best_metrics = metrics[best_name]
        print(f"Expected Business Cost: {best_metrics.get('optimal_cost', 'N/A')}")
    print("=" * 80)


if __name__ == "__main__":
    main()
