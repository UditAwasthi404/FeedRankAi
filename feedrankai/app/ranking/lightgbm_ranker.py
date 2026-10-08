"""
LightGBM Ranker Implementation.

Algorithm:
Implements Gradient Boosted Decision Trees using Microsoft's LightGBM library.
1. `train`: Instantiates an LGBMClassifier using hyperparameters from config, 
   fits it to X and y. LightGBM builds trees leaf-wise (best-first) rather than 
   level-wise (depth-first). This means it chooses the leaf with max delta loss to grow.
2. `predict`: Uses the trained ensemble to output probability scores for the 
   positive class.
3. `rank`: Takes candidate posts, predicts their interaction probabilities, 
   and returns a sorted feed.

Time Complexity:
- Training: O(N * D) roughly, where N is samples and D is features, because LightGBM 
  uses Gradient-based One-Side Sampling (GOSS) and Exclusive Feature Bundling (EFB) 
  to vastly reduce the number of data instances and features evaluated at each split.
- Inference: O(T * D) which is exceptionally fast for serving.

Why this approach:
LightGBM is often faster than XGBoost and yields comparable or better accuracy. 
Leaf-wise growth converges much faster than level-wise growth, though it is more 
prone to overfitting if `max_depth` or `num_leaves` isn't constrained. It is an excellent 
production choice for high-throughput ranking systems like feeds.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
import joblib

from feedrankai.app.models.domain import RankedFeed, RankedItem
from feedrankai.app.ranking.base_ranker import BaseRanker


class LightGBMRanker(BaseRanker):
    """
    Gradient boosted decision trees ranker utilizing LightGBM library.
    """
    def __init__(self):
        self.model = None

    def train(self, X: pd.DataFrame, y: pd.Series, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train the LightGBM model using the provided configuration.
        """
        lgb_config = config.get("lightgbm", {})
        n_estimators = lgb_config.get("n_estimators", 100)
        learning_rate = lgb_config.get("learning_rate", 0.05)
        num_leaves = lgb_config.get("num_leaves", 31)
        random_state = config.get("random_seed", 42)

        self.model = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_state,
            n_jobs=-1
        )
        
        # Fit the model
        self.model.fit(X, y)
        
        return {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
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
        Serialize parameters using joblib (recommended for LightGBM/sklearn).
        """
        if self.model is None:
            raise ValueError("Cannot save an untrained model.")
        joblib.dump(self.model, path + ".joblib")

    def load(self, path: str) -> None:
        """
        Restore parameters from joblib.
        """
        self.model = joblib.load(path + ".joblib")

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Expose LightGBM split importance metrics.
        """
        if self.model is None:
            raise ValueError("Model is not trained.")
            
        importances = self.model.feature_importances_
        if hasattr(self.model, "feature_name_"):
            feature_names = self.model.feature_name_
            return {name: float(imp) for name, imp in zip(feature_names, importances)}
        
        return {f"feature_{i}": float(imp) for i, imp in enumerate(importances)}
