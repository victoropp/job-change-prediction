import pytest
import numpy as np
from src.cost_optimizer import CostOptimizer

@pytest.fixture
def optimizer():
    return CostOptimizer(fn_cost=5.0, fp_cost=1.0)

def test_calculate_cost(optimizer):
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    # TN=1, FP=1, FN=1, TP=1
    # Cost = 1*0 + 1*1.0 + 1*5.0 + 1*0 = 6.0
    cost = optimizer.calculate_cost(y_true, y_pred)
    assert cost == 6.0

def test_calculate_normalized_cost(optimizer):
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    # Total cost = 6.0, n = 4
    # Normalized = 1.5
    norm_cost = optimizer.calculate_normalized_cost(y_true, y_pred)
    assert norm_cost == 1.5

def test_find_optimal_threshold(optimizer):
    y_true = np.array([0, 0, 1, 1, 1])
    # Probabilities: 
    # 0 -> 0.1 (TN)
    # 0 -> 0.8 (FP)
    # 1 -> 0.2 (FN)
    # 1 -> 0.9 (TP)
    # 1 -> 0.9 (TP)
    y_proba = np.array([0.1, 0.8, 0.2, 0.9, 0.9])
    
    # If threshold = 0.5:
    # Preds: [0, 1, 0, 1, 1]
    # TN=1, FP=1, FN=1, TP=2
    # Cost = 1*1.0 + 1*5.0 = 6.0
    
    # If threshold = 0.85:
    # Preds: [0, 0, 0, 1, 1]
    # TN=2, FP=0, FN=1, TP=2
    # Cost = 0*1.0 + 1*5.0 = 5.0 (Better)
    
    optimal_thresh, metrics = optimizer.find_optimal_threshold(y_true, y_proba, thresholds=np.arange(0.1, 1.0, 0.1))
    
    # Should be around 0.8 or 0.9 to avoid the FP at 0.8
    # At 0.8: Preds [0, 1, 0, 1, 1] -> Cost 6.0
    # At 0.9: Preds [0, 0, 0, 1, 1] -> Cost 5.0
    
    # Wait, at 0.9 (inclusive), 0.9 is TP.
    # If threshold is 0.9, 0.9 >= 0.9 is True.
    
    assert metrics['cost'] <= 6.0 / 5.0
