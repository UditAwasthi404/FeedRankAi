import pytest
from feedrankai.app.config.constants import ModelType, RetrieverType
from feedrankai.app.ranking.ranker_factory import RankerFactory
from feedrankai.app.retrieval.retriever_factory import RetrieverFactory


def test_factories_creation() -> None:
    """
    Verifies factories generate instances for all registered type values.
    """
    config = {}
    
    # Test RankerFactory returns concrete subclasses
    for model_type in ModelType:
        ranker = RankerFactory.create(model_type, config)
        assert ranker is not None

    # Test RetrieverFactory returns concrete subclasses
    for retriever_type in RetrieverType:
        retriever = RetrieverFactory.create(retriever_type, config)
        assert retriever is not None
