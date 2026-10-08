"""
Feature Pipeline Definition.

Algorithm:
The `build_feature_pipeline` function constructs a Scikit-Learn Pipeline.
1. Combines Interactions with Users and Posts (`UserItemCombiner`).
2. Extracts temporal cyclics (`TemporalFeaturesExtractor`).
3. Encodes categoricals (`CategoricalEncoder`).
4. Drops columns that are not features (like raw strings, timestamps, hidden target scores).

Time Complexity: O(N) where N is the number of rows in the interaction dataset.
Pipeline execution is linear with respect to the data size because all transformers are vectorized.

Why this approach:
Using a Scikit-Learn Pipeline guarantees that the exact same transformations applied during training 
are applied during inference. This completely eliminates "training-serving skew", a common issue 
in ML systems where the training data processing code diverges from the live prediction code.
"""

from typing import List
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

from feedrankai.app.features.transformers import (
    UserItemCombiner,
    TemporalFeaturesExtractor,
    CategoricalEncoder,
)



class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drops non-feature columns from the final dataset."""
    def __init__(self, cols_to_drop: List[str]):
        self.cols_to_drop = cols_to_drop

    def fit(self, X: pd.DataFrame, y=None) -> 'ColumnDropper':
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        # Drop columns if they exist
        drop_cols = [c for c in self.cols_to_drop if c in X_out.columns]
        return X_out.drop(columns=drop_cols)


def build_feature_pipeline(users_df: pd.DataFrame, posts_df: pd.DataFrame) -> Pipeline:
    """
    Constructs the feature engineering pipeline.

    Args:
        users_df: Base dataframe of user profiles.
        posts_df: Base dataframe of post attributes.

    Returns:
        Pipeline: A scikit-learn pipeline ready for fit_transform on interactions.
    """
    
    # Columns we don't want the ML model to see (IDs, strings, targets, timestamps)
    cols_to_drop = [
        "user_id", "post_id", "username", "country", "interests",
        "timestamp", "creation_time", 
        "is_click", "is_like", "is_comment", "is_share", "watch_time", "match_score_hidden"
    ]

    pipeline = Pipeline([
        ("combiner", UserItemCombiner(users_df=users_df, posts_df=posts_df)),
        ("temporal", TemporalFeaturesExtractor(time_column="timestamp")),
        ("categorical", CategoricalEncoder()),
        ("dropper", ColumnDropper(cols_to_drop=cols_to_drop)),
    ])
    
    return pipeline


def prepare_training_dataset(
    interactions_df: pd.DataFrame, 
    users_df: pd.DataFrame, 
    posts_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Utility function to prepare X and y for model training.
    
    Algorithm:
    1. Fits the pipeline on the input data.
    2. Extracts the target label. For this portfolio, we'll predict 'is_like'.
    3. Returns X (features) and y (target).
    """
    pipeline = build_feature_pipeline(users_df, posts_df)
    
    # Transform features
    X = pipeline.fit_transform(interactions_df)
    
    # Extract target (e.g. predicting likes)
    # Alternatively, you could predict clicks or a composite score.
    y = interactions_df["is_like"]
    
    return X, y
