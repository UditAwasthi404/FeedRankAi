"""
Random Forest Ranker Implementation.

Algorithm:
Implements a Random Forest Classifier using Scikit-Learn to rank items.
1. `train`: Instantiates a RandomForestClassifier using hyperparameters from the config, 
   fits it to the provided X (features) and y (target) data.
2. `predict`: Runs the trained model's `predict_proba` method to get the probability 
   of the positive class (e.g. probability of a Like). This probability acts as the ranking score.
3. `rank`: Takes a user ID and a list of candidate posts, merges them with features, 
   predicts scores, and returns a sorted `RankedFeed`.

Time Complexity:
- Training: O(N * log(N) * D * T) where N is samples, D is features, T is number of trees.
- Inference: O(T * D) per sample, which is very fast and parallelizable.

Why this approach:
Random Forest is a strong, robust baseline model. It resists overfitting well without heavy tuning, 
making it an ideal first model to evaluate the feature pipeline before moving to gradient boosting 
methods like XGBoost or Neural Networks.
"""

import pickle
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from feedrankai.app.models.domain import RankedFeed, RankedItem
from feedrankai.app.ranking.base_ranker import BaseRanker


class RandomForestRanker(BaseRanker):
    """
    Random Forest implementation for recommendation ranking.
    """
    def __init__(self):
        self.model = None

    def train(self, X: pd.DataFrame, y: pd.Series, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train the Random Forest model using the provided configuration.
        """
        rf_config = config.get("random_forest", {})
        n_estimators = rf_config.get("n_estimators", 100)
        max_depth = rf_config.get("max_depth", 10)
        min_samples_split = rf_config.get("min_samples_split", 5)
        random_state = config.get("random_seed", 42)

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1 # Use all cores for speed
        )
        
        # Fit the model
        self.model.fit(X, y)
        
        # Return basic training metrics (RF doesn't have loss curves like NNs)
        return {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "classes": self.model.classes_.tolist()
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probability scores. Returns the probability of class 1.
        """
        if self.model is None:
            raise ValueError("Model is not trained. Call train() or load() first.")
        
        # predict_proba returns array of shape (n_samples, n_classes). We want class 1.
        return self.model.predict_proba(X)[:, 1]

    def rank(
        self,
        user_id: str,
        candidates: List[str],
        features: pd.DataFrame
    ) -> RankedFeed:
        """
        Score candidate items and return a sorted feed.
        """
        if features.empty:
            return RankedFeed(user_id=user_id, items=[])

        # Predict scores for the candidates
        scores = self.predict(features)
        
        # Create RankedItem objects
        ranked_items = []
        for i, post_id in enumerate(candidates):
            ranked_items.append(
                RankedItem(post_id=post_id, score=float(scores[i]))
            )
            
        # Sort descending by score
        ranked_items.sort(key=lambda x: x.score, reverse=True)
        
        return RankedFeed(user_id=user_id, items=ranked_items)

    def save(self, path: str) -> None:
        """
        Serialize parameters using pickle.
        """
        if self.model is None:
            raise ValueError("Cannot save an untrained model.")
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: str) -> None:
        """
        Restore parameters from pickle.
        """
        with open(path, "rb") as f:
            self.model = pickle.load(f)

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Expose Random Forest Gini importance metrics.
        Requires feature names to be attached during training.
        """
        if self.model is None:
            raise ValueError("Model is not trained.")
            
        importances = self.model.feature_importances_
        # If the model was trained on a dataframe, feature_names_in_ is available
        if hasattr(self.model, "feature_names_in_"):
            feature_names = self.model.feature_names_in_
            return {name: float(imp) for name, imp in zip(feature_names, importances)}
        
        # Fallback if no names
        return {f"feature_{i}": float(imp) for i, imp in enumerate(importances)}
