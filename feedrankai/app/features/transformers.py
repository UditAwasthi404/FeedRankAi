"""
Feature Engineering Transformations.

Algorithm:
Provides custom Scikit-Learn transformers to handle FeedRankAI specific data transformations.
1. `UserItemCombiner`: Merges user, post, and interaction dataframes into a single flattened structure.
2. `TargetEncoder`: Extracts the learning target (e.g., `is_like` or a combined engagement score).
3. `TemporalFeaturesExtractor`: Converts timestamps into cyclical features (hour of day, day of week) 
   using sine/cosine transformations to preserve cyclical proximity (e.g. 23:00 is close to 01:00).

Time Complexity: 
- Merging: O(I) where I is the number of interactions (using pandas highly optimized joins).
- Temporal Extraction: O(N) where N is the number of rows.

Why this approach:
We use Scikit-Learn's TransformerMixin to ensure our feature engineering logic is reusable 
and avoids data leakage between train/test splits. Cyclical encoding is crucial for temporal models 
because simple label encoding (0-23) falsely implies 0 and 23 are far apart.
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class UserItemCombiner(BaseEstimator, TransformerMixin):
    """
    Joins interactions with user and post metadata to create a flat feature table.
    """
    def __init__(self, users_df: pd.DataFrame, posts_df: pd.DataFrame):
        # We store copies or references to the metadata dataframes
        self.users_df = users_df.set_index("user_id")
        self.posts_df = posts_df.set_index("post_id")

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'UserItemCombiner':
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Merge the interaction dataframe (X) with user and post details.
        """
        # Join with users
        X_merged = X.join(self.users_df, on="user_id", rsuffix="_user")
        
        # Join with posts
        X_merged = X_merged.join(self.posts_df, on="post_id", rsuffix="_post")
        
        return X_merged


class TemporalFeaturesExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts time-based features from the interaction timestamp and applies cyclical encoding.
    """
    def __init__(self, time_column: str = "timestamp"):
        self.time_column = time_column

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'TemporalFeaturesExtractor':
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        
        if self.time_column in X_out.columns:
            # Convert to datetime if it's not already
            if not pd.api.types.is_datetime64_any_dtype(X_out[self.time_column]):
                X_out[self.time_column] = pd.to_datetime(X_out[self.time_column])
                
            timestamps = pd.to_datetime(
            X_out[self.time_column],
            errors="coerce",
            )

            hour = timestamps.dt.hour
            day_of_week = timestamps.dt.dayofweek
            
            # Cyclical encoding for hour (0-23)
            X_out['hour_sin'] = np.sin(hour * (2. * np.pi / 24))
            X_out['hour_cos'] = np.cos(hour * (2. * np.pi / 24))
            
            # Cyclical encoding for day of week (0-6)
            X_out['day_sin'] = np.sin(day_of_week * (2. * np.pi / 7))
            X_out['day_cos'] = np.cos(day_of_week * (2. * np.pi / 7))
            
            # We can drop the original timestamp if desired, but we'll keep it for debugging
            # Usually, you drop it before training the model.
            
        return X_out

class CategoricalEncoder(BaseEstimator, TransformerMixin):
    """
    Automatically encodes every categorical column in the dataframe.

    This prevents errors when new categorical columns are added to the
    dataset because no manual column list is required.
    """

    def __init__(self):
        self.categories_ = {}

    def fit(self, X: pd.DataFrame, y=None):
        categorical_columns = X.select_dtypes(
            include=["object", "category"]
        ).columns

        for col in categorical_columns:
            self.categories_[col] = (
                X[col]
                .astype("category")
                .cat.categories
            )

        return self

    def transform(self, X: pd.DataFrame):
        X = X.copy()

        for col, categories in self.categories_.items():

            if col not in X.columns:
                continue

            dtype = pd.CategoricalDtype(
                categories=categories,
                ordered=False,
            )

            X[col] = (
                X[col]
                .astype(dtype)
                .cat.codes
            )

        return X