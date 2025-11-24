"""
Cost-Sensitive Optimization Module
Implements business cost functions and threshold optimization

Author: Victor Collins Oppon
"""

import numpy as np
from sklearn.metrics import confusion_matrix, make_scorer
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class CostOptimizer:
    """
    Cost-sensitive threshold optimizer for binary classification.

    Assumes business costs where False Negatives (missing leavers)
    are more expensive than False Positives (wasted retention efforts).

    Industry standard: FN cost ≈ 5x FP cost
    - FN: Lost productivity + recruiting + training new hire
    - FP: Cost of retention intervention
    """

    def __init__(self, fn_cost: float = 5.0, fp_cost: float = 1.0):
        """
        Initialize cost optimizer.

        Args:
            fn_cost: Cost of a false negative (missing a leaver)
            fp_cost: Cost of a false positive (false alarm)
        """
        self.fn_cost = fn_cost
        self.fp_cost = fp_cost
        self.tn_cost = 0.0  # No cost for true negatives
        self.tp_cost = 0.0  # No cost for true positives (benefit, actually)

    def calculate_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate total business cost for predictions.

        Args:
            y_true: True labels (0 or 1)
            y_pred: Predicted labels (0 or 1)

        Returns:
            Total cost (lower is better)
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        total_cost = (
            tn * self.tn_cost +
            fp * self.fp_cost +
            fn * self.fn_cost +
            tp * self.tp_cost
        )

        return total_cost

    def calculate_normalized_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate normalized cost (cost per sample).

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Average cost per sample
        """
        total_cost = self.calculate_cost(y_true, y_pred)
        return total_cost / len(y_true)

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        thresholds: np.ndarray = None
    ) -> Tuple[float, Dict]:
        """
        Find threshold that minimizes total business cost.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities for positive class
            thresholds: Array of thresholds to test (default: 0.01 to 0.99)

        Returns:
            Tuple of (optimal_threshold, metrics_dict)
        """
        if thresholds is None:
            thresholds = np.arange(0.01, 1.0, 0.01)

        costs = []
        metrics_list = []

        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)

            # Calculate cost
            cost = self.calculate_normalized_cost(y_true, y_pred)
            costs.append(cost)

            # Calculate metrics
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

            metrics_list.append({
                'threshold': threshold,
                'cost': cost,
                'recall': recall,
                'precision': precision,
                'f1': f1,
                'tp': tp,
                'tn': tn,
                'fp': fp,
                'fn': fn
            })

        # Find optimal threshold
        optimal_idx = np.argmin(costs)
        optimal_threshold = thresholds[optimal_idx]
        optimal_metrics = metrics_list[optimal_idx]

        return optimal_threshold, optimal_metrics

    def cost_scorer(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """
        Sklearn-compatible scorer that returns negative cost (for minimization).

        Args:
            y_true: True labels
            y_proba: Predicted probabilities for positive class

        Returns:
            Negative normalized cost (higher is better for sklearn)
        """
        # Find optimal threshold for this fold
        optimal_threshold, _ = self.find_optimal_threshold(y_true, y_proba)

        # Make predictions with optimal threshold
        y_pred = (y_proba >= optimal_threshold).astype(int)

        # Return negative cost (sklearn maximizes scores)
        return -self.calculate_normalized_cost(y_true, y_pred)

    def make_scorer(self):
        """
        Create sklearn-compatible scorer for GridSearchCV/RandomizedSearchCV.

        Returns:
            Scorer object
        """
        return make_scorer(
            self.cost_scorer,
            needs_proba=True,
            greater_is_better=True
        )

    def evaluate_model(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        threshold: float = 0.5
    ) -> Dict:
        """
        Comprehensive evaluation of model predictions.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            threshold: Classification threshold

        Returns:
            Dictionary with all metrics and costs
        """
        y_pred = (y_proba >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        total_cost = self.calculate_cost(y_true, y_pred)
        normalized_cost = total_cost / len(y_true)

        # Calculate cost breakdown
        fp_total_cost = fp * self.fp_cost
        fn_total_cost = fn * self.fn_cost

        return {
            'threshold': threshold,
            'recall': recall,
            'precision': precision,
            'specificity': specificity,
            'f1_score': f1,
            'confusion_matrix': {
                'tn': int(tn),
                'fp': int(fp),
                'fn': int(fn),
                'tp': int(tp)
            },
            'costs': {
                'total_cost': float(total_cost),
                'normalized_cost': float(normalized_cost),
                'fp_cost': float(fp_total_cost),
                'fn_cost': float(fn_total_cost),
                'cost_per_fp': float(self.fp_cost),
                'cost_per_fn': float(self.fn_cost)
            }
        }


def calculate_savings(
    current_cost: float,
    new_cost: float,
    sample_size: int,
    annual_volume: int = None
) -> Dict:
    """
    Calculate cost savings from model improvement.

    Args:
        current_cost: Current normalized cost per sample
        new_cost: New normalized cost per sample
        sample_size: Number of samples in validation set
        annual_volume: Expected annual volume of predictions

    Returns:
        Dictionary with savings calculations
    """
    savings_per_sample = current_cost - new_cost
    percentage_improvement = (savings_per_sample / current_cost * 100) if current_cost > 0 else 0

    total_savings = savings_per_sample * sample_size

    result = {
        'savings_per_sample': float(savings_per_sample),
        'percentage_improvement': float(percentage_improvement),
        'total_validation_savings': float(total_savings),
        'current_cost_per_sample': float(current_cost),
        'new_cost_per_sample': float(new_cost)
    }

    if annual_volume is not None:
        annual_savings = savings_per_sample * annual_volume
        result['estimated_annual_savings'] = float(annual_savings)
        result['annual_volume'] = int(annual_volume)

    return result


if __name__ == "__main__":
    # Test the cost optimizer
    print("=" * 60)
    print("Cost Optimizer Module - Test")
    print("=" * 60)

    # Create synthetic test data
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.binomial(1, 0.25, n_samples)  # 25% positive class
    y_proba = np.random.beta(2, 5, n_samples)  # Simulated probabilities

    # Initialize optimizer with 5:1 cost ratio
    optimizer = CostOptimizer(fn_cost=5.0, fp_cost=1.0)

    # Test with default 0.5 threshold
    print("\n1. Evaluation at default threshold (0.5):")
    metrics_default = optimizer.evaluate_model(y_true, y_proba, threshold=0.5)
    print(f"   Recall: {metrics_default['recall']:.3f}")
    print(f"   Precision: {metrics_default['precision']:.3f}")
    print(f"   F1: {metrics_default['f1_score']:.3f}")
    print(f"   Total Cost: {metrics_default['costs']['total_cost']:.1f}")
    print(f"   Cost per Sample: {metrics_default['costs']['normalized_cost']:.3f}")

    # Find optimal threshold
    print("\n2. Finding optimal threshold:")
    optimal_threshold, optimal_metrics = optimizer.find_optimal_threshold(y_true, y_proba)
    print(f"   Optimal Threshold: {optimal_threshold:.3f}")
    print(f"   Recall: {optimal_metrics['recall']:.3f}")
    print(f"   Precision: {optimal_metrics['precision']:.3f}")
    print(f"   F1: {optimal_metrics['f1']:.3f}")
    print(f"   Cost per Sample: {optimal_metrics['cost']:.3f}")

    # Calculate savings
    print("\n3. Cost savings analysis:")
    savings = calculate_savings(
        current_cost=metrics_default['costs']['normalized_cost'],
        new_cost=optimal_metrics['cost'],
        sample_size=n_samples,
        annual_volume=10000
    )
    print(f"   Savings per Sample: {savings['savings_per_sample']:.3f}")
    print(f"   Improvement: {savings['percentage_improvement']:.1f}%")
    print(f"   Estimated Annual Savings: {savings['estimated_annual_savings']:.1f} cost units")

    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)
