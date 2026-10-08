"""
Feature Importance Computation.

Algorithm:
1. `compute_model_feature_importance`: Extracts the native feature importances from 
   tree-based models (Random Forest, XGBoost, LightGBM). These models natively calculate 
   how much each feature contributes to the reduction of loss (Gini impurity or Gradient).
2. `compute_permutation_importance`: Uses scikit-learn's Permutation Importance to shuffle 
   each feature column one by one, measuring the drop in performance (e.g. NDCG or AUC). 
   If performance drops drastically, the feature is highly important.

Time Complexity:
- Native extraction: O(D) where D is number of features (Instant).
- Permutation: O(D * R * Inference) where R is number of repeats. This is extremely slow 
  for large datasets, hence usually run on a small validation sample.

Why this approach:
Explainability is a core requirement in modern ML engineering to prevent bias and debug models. 
Native tree importance is fast but can be biased towards high-cardinality features. Permutation 
importance is model-agnostic (works for Neural Nets too) and represents true causal impact on 
the evaluation metric, though at a high computational cost.
"""

from typing import Any, Dict, List
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, roc_auc_score


def compute_model_feature_importance(model: Any, feature_names: List[str] = None) -> Dict[str, float]:
    """
    Extract native feature importances from tree-based models.
    """
    importances = {}
    
    # Check for scikit-learn / XGBoost style
    if hasattr(model, "feature_importances_"):
        raw_importances = model.feature_importances_
        names = feature_names
        
        # Try to pull names from model if not provided
        if names is None and hasattr(model, "feature_names_in_"):
            names = model.feature_names_in_
            
        if names is None:
            names = [f"feature_{i}" for i in range(len(raw_importances))]
            
        importances = {name: float(imp) for name, imp in zip(names, raw_importances)}
        
    return importances


def compute_permutation_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    config: Dict[str, Any],
) -> Dict[str, float]:
    """
    Compute permutation importance by shuffling features.
    Warning: Computationally expensive. Pass a small sample of X (e.g. 1000 rows).
    """
    n_repeats = config.get("explainability", {}).get("permutation_repeats", 5)
    
    # We need a scorer. For classification/ranking, ROC AUC is a good proxy metric 
    # that permutation_importance can use easily.
    scorer = make_scorer(roc_auc_score, needs_proba=True)
    
    # Run permutation
    result = permutation_importance(
        model, X, y, 
        scoring=scorer, 
        n_repeats=n_repeats, 
        random_state=42, 
        n_jobs=-1
    )
    
    importances = {}
    for i, col in enumerate(X.columns):
        # We store the mean importance score drop
        importances[col] = float(result.importances_mean[i])
        
    return importances
