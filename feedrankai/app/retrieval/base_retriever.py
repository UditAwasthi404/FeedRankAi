from abc import ABC, abstractmethod
from typing import Any, Dict
import pandas as pd
from feedrankai.app.models.domain import CandidateSet


class BaseRetriever(ABC):
    """
    Abstract Base Class for all candidate retriever engines.
    Adding a new retrieval method requires implementing these interfaces.
    """
    @abstractmethod
    def retrieve(self, user_id: str, k: int, config: Dict[str, Any]) -> CandidateSet:
        """
        Retrieves top k candidates for targeted user profiles.
        """
        pass

    @abstractmethod
    def build_index(self, data: pd.DataFrame, config: Dict[str, Any]) -> None:
        """
        Indexes records or setups retrieval matrices.
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """
        Serializes indexed indices or retriever metadata.
        """
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """
        Restores indices or retriever states.
        """
        pass
