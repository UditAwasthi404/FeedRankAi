"""
XGBoost Ranker Implementation.

Algorithm:
Implements Gradient Boosted Decision Trees using the XGBoost library.
1. `train`: Instantiates an XGBClassifier using hyperparameters from config, 
   fits it to X and y. XGBoost builds trees sequentially, where each tree 
   attempts to correct the errors of the previous sequence.
2. `predict`: Uses the trained ensemble to output probability scores for the 
   positive class.
3. `rank`: Takes candidate posts, predicts their interaction probabilities, 
   and returns a sorted feed.

Time Complexity:
- Training: O(T * K * D * N * log(N)) where T is trees, K is leaves, D is max depth, N is samples.
  XGBoost's histogram-based splitting drastically reduces this in practice compared to basic implementations.
- Inference: O(T * D) which is exceptionally fast for serving.

Why this approach:
XGBoost is the industry standard for tabular data ranking problems. It consistently 
outperforms Random Forests because it focuses on minimizing the residual errors directly 
rather than just averaging independent trees. It handles sparse data well and has excellent 
computational efficiency.
"""

import pickle
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from feedrankai.app.models.domain import RankedFeed, RankedItem
from feedrankai.app.ranking.base_ranker import BaseRanker


class XGBoostRanker(BaseRanker):
    """
    Gradient boosted decision trees ranker utilizing XGBoost library.
    """
    def __init__(self):
        self.model = None

    def train(self, X: pd.DataFrame, y: pd.Series, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train the XGBoost model using the provided configuration.
        """
        xgb_config = config.get("xgboost", {})
        n_estimators = xgb_config.get("n_estimators", 100)
        learning_rate = xgb_config.get("learning_rate", 0.1)
        max_depth = xgb_config.get("max_depth", 6)
        objective = xgb_config.get("objective", "binary:logistic")
        random_state = config.get("random_seed", 42)

        self.model = XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            objective=objective,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss"
        )
        
        # Fit the model
        self.model.fit(X, y)
        
        return {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "classes": self.model.classes_.tolist()
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probability scores for the positive class (class 1).
        """
        if self.model is None:
            raise ValueError("Model is not trained. Call train() or load() first.")
        
        return self.model.predict_proba(X)[:, 1]

    def rank(
        self,
        user_id: str,
        candidates: List[str],
        features: pd.DataFrame
    ) -> RankedFeed:
        """
        Score candidate items and sort ranked sets.
        """
        if features.empty:
            return RankedFeed(user_id=user_id, items=[])

        scores = self.predict(features)
        
        ranked_items = []
        for i, post_id in enumerate(candidates):
            ranked_items.append(
                RankedItem(post_id=post_id, score=float(scores[i]))
            )
            
        ranked_items.sort(key=lambda x: x.score, reverse=True)
        
        return RankedFeed(user_id=user_id, items=ranked_items)

    def save(self, path: str) -> None:
        """
        Serialize parameters to disk. XGBoost recommends its own JSON/UBJSON format, 
        but we'll use pickle to align with the registry's generic contract, 
        or alternatively save_model(). We use save_model for best compatibility.
        """
        if self.model is None:
            raise ValueError("Cannot save an untrained model.")
        # We append .json to the path to use the native format if possible, 
        # but the registry provides a raw path. We'll use the native save_model.
        self.model.save_model(path + ".json")

    def load(self, path: str) -> None:
        """
        Restore parameters.
        """
        self.model = XGBClassifier()
        self.model.load_model(path + ".json")

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Expose XGBoost feature importance metrics.
        """
        if self.model is None:
            raise ValueError("Model is not trained.")
            
        importances = self.model.feature_importances_
        if hasattr(self.model, "feature_names_in_"):
            feature_names = self.model.feature_names_in_
            return {name: float(imp) for name, imp in zip(feature_names, importances)}
        
        return {f"feature_{i}": float(imp) for i, imp in enumerate(importances)}
