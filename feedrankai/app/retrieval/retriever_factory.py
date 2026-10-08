from typing import Any, Dict, List
from feedrankai.app.config.constants import RetrieverType
from feedrankai.app.retrieval.base_retriever import BaseRetriever
from feedrankai.app.retrieval.faiss_retriever import FAISSRetriever
from feedrankai.app.retrieval.hybrid_retriever import HybridRetriever
from feedrankai.app.retrieval.random_retriever import RandomRetriever


class RetrieverFactory:
    """
    Constructs concrete instances of BaseRetriever based on RetrieverType enum mappings.
    Adding a new retriever method requires mapping the enum here with zero edits to application logic.
    """
    @staticmethod
    def create(retriever_type: RetrieverType, config: Dict[str, Any]) -> BaseRetriever:
        """
        Creates and returns retriever subclasses.
        """
        if retriever_type == RetrieverType.RANDOM:
            return RandomRetriever()
        elif retriever_type == RetrieverType.FAISS:
            return FAISSRetriever()
        elif retriever_type == RetrieverType.HYBRID:
            return HybridRetriever()
        else:
            raise ValueError(f"Retriever mapping not registered for '{retriever_type}'")

    @staticmethod
    def registered_retrievers() -> List[RetrieverType]:
        """
        Gathers list of registered retrievers.
        """
        return list(RetrieverType)

