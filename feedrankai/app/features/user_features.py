from typing import Any, Dict
import pandas as pd


def compute_user_features(
    users: pd.DataFrame,
    interactions: pd.DataFrame,
    config: Dict[str, Any]
) -> pd.DataFrame:
    """
    TODO:
    Compute user-level features (historical activity metrics, user category affinities).
    """
    raise NotImplementedError(
        "compute_user_features is not implemented. Please implement user feature calculation."
    )
