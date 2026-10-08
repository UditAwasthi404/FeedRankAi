from abc import ABC, abstractmethod
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from feedrankai.app.models.domain import RankedFeed


class BaseRanker(ABC):
    """
    Abstract Base Class for all ranking models.
    Adding a new ranking method requires implementing these interfaces.
    """
    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Trains model architectures returning metrics dictionaries.
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts interaction likelihood matrices.
        """
        pass

    @abstractmethod
    def rank(
        self,
        user_id: str,
        candidates: List[str],
        features: pd.DataFrame
    ) -> RankedFeed:
        """
        Scores candidate sets yielding ranked lists.
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """
        Serializes weights or model parameters.
        """
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """
        Restores model components.
        """
        pass

    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Calculates and maps feature contributions.
        """
        pass
