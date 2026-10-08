"""
Evaluation Metrics Implementation.

Algorithm:
Implements standard recommendation and regression metrics.
1. `ndcg_at_k`: Normalised Discounted Cumulative Gain. Sorts predictions, assigns relevance based on 
   true labels, and applies logarithmic discount. Normalises against ideal sort.
2. `precision_at_k` & `recall_at_k`: Basic classification metrics restricted to top-K predictions.
3. `mrr`: Mean Reciprocal Rank. Looks for the position of the first relevant item.
4. `mae`, `rmse`, `r_squared`: Standard regression metrics using scikit-learn.

Time Complexity:
- Sorting for ranking metrics: O(N * log(N)) per user.
- Regression metrics: O(N) over all predictions.

Why this approach:
We rely on standard mathematical definitions for recommendation metrics. `scikit-learn` handles 
regression metrics highly efficiently. For ranking metrics (NDCG, MRR), custom implementations 
are provided because scikit-learn's ranking metrics are often cumbersome for Top-K user-grouped data.
"""

import math
from typing import List
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _get_top_k_indices(y_pred: List[float], k: int) -> List[int]:
    """Helper to return the original indices of the top K predicted scores."""
    # argsort sorts ascending, so we reverse it
    return np.argsort(y_pred)[::-1][:k].tolist()


def ndcg_at_k(y_true: List[float], y_pred: List[float], k: int) -> float:
    """
    Compute Normalised Discounted Cumulative Gain at K.
    """
    if not y_true or not y_pred:
        return 0.0

    # Get indices of top K predictions
    top_k_idx = _get_top_k_indices(y_pred, k)
    
    # Calculate DCG
    dcg = 0.0
    for i, idx in enumerate(top_k_idx):
        rel = y_true[idx]
        # logarithmic discount
        dcg += rel / math.log2(i + 2)  # i+2 because i is 0-indexed and log2(1) is 0

    # Calculate IDCG (Ideal DCG - sorting true labels descending)
    ideal_true = sorted(y_true, reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_true):
        idcg += rel / math.log2(i + 2)

    if idcg == 0.0:
        return 0.0
        
    return dcg / idcg


def precision_at_k(y_true: List[int], y_pred: List[float], k: int) -> float:
    """
    Compute Precision@K.
    """
    top_k_idx = _get_top_k_indices(y_pred, k)
    relevant_retrieved = sum([1 for idx in top_k_idx if y_true[idx] > 0])
    return relevant_retrieved / k if k > 0 else 0.0


def recall_at_k(y_true: List[int], y_pred: List[float], k: int) -> float:
    """
    Compute Recall@K.
    """
    total_relevant = sum([1 for y in y_true if y > 0])
    if total_relevant == 0:
        return 0.0
        
    top_k_idx = _get_top_k_indices(y_pred, k)
    relevant_retrieved = sum([1 for idx in top_k_idx if y_true[idx] > 0])
    return relevant_retrieved / total_relevant


def mrr(y_true: List[int], y_pred: List[float]) -> float:
    """
    Compute Mean Reciprocal Rank.
    """
    sorted_idx = _get_top_k_indices(y_pred, len(y_pred))
    for i, idx in enumerate(sorted_idx):
        if y_true[idx] > 0:
            return 1.0 / (i + 1.0)
    return 0.0


def hit_rate(y_true: List[int], y_pred: List[float], k: int) -> float:
    """
    Compute Hit Rate@K (1 if any relevant item appears in top-K).
    """
    top_k_idx = _get_top_k_indices(y_pred, k)
    return 1.0 if any(y_true[idx] > 0 for idx in top_k_idx) else 0.0


def mae(y_true: List[float], y_pred: List[float]) -> float:
    """
    Compute Mean Absolute Error.
    """
    return float(mean_absolute_error(y_true, y_pred))


def rmse(y_true: List[float], y_pred: List[float]) -> float:
    """
    Compute Root Mean Squared Error.
    """
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def r_squared(y_true: List[float], y_pred: List[float]) -> float:
    """
    Compute coefficient of determination (R²).
    """
    return float(r2_score(y_true, y_pred))
