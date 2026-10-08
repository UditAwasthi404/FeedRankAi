from functools import lru_cache
from feedrankai.app.config.settings import Settings
from feedrankai.app.experiment.manager import ExperimentManager
from feedrankai.app.experiment.registry import ModelRegistry
from feedrankai.app.ranking.ranker_factory import RankerFactory
from feedrankai.app.retrieval.retriever_factory import RetrieverFactory


@lru_cache()
def get_settings() -> Settings:
    """
    LRU cached settings loader.
    """
    return Settings()


def get_ranker_factory() -> RankerFactory:
    """
    RankerFactory injection provider.
    """
    return RankerFactory()


def get_retriever_factory() -> RetrieverFactory:
    """
    RetrieverFactory injection provider.
    """
    return RetrieverFactory()


def get_experiment_manager() -> ExperimentManager:
    """
    ExperimentManager injection provider.
    """
    settings = get_settings()
    return ExperimentManager(experiments_dir=settings.experiments_dir)


def get_model_registry() -> ModelRegistry:
    """
    ModelRegistry injection provider.
    """
    settings = get_settings()
    return ModelRegistry(models_dir=settings.models_dir)
