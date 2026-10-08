from typing import Any, Dict, List
from feedrankai.app.config.constants import ModelType
from feedrankai.app.ranking.base_ranker import BaseRanker
from feedrankai.app.ranking.lightgbm_ranker import LightGBMRanker
from feedrankai.app.ranking.neural_ranker import NeuralRanker
from feedrankai.app.ranking.random_forest_ranker import RandomForestRanker
from feedrankai.app.ranking.xgboost_ranker import XGBoostRanker


class RankerFactory:
    """
    Factory mapping ModelType enums to concrete BaseRanker subclasses.
    Adding a new ranker: (1) subclass BaseRanker, (2) add a branch here — zero other changes.
    """

    @staticmethod
    def create(model_type: ModelType, config: Dict[str, Any]) -> BaseRanker:
        """
        Instantiates and returns the concrete ranker for the given ModelType.

        Args:
            model_type: One of ModelType enum values.
            config: YAML-loaded hyperparameters dict passed to the ranker.

        Returns:
            A concrete BaseRanker instance (untrained).
        """
        if model_type == ModelType.RANDOM_FOREST:
            return RandomForestRanker()
        elif model_type == ModelType.XGBOOST:
            return XGBoostRanker()
        elif model_type == ModelType.LIGHTGBM:
            return LightGBMRanker()
        elif model_type == ModelType.NEURAL:
            return NeuralRanker()
        else:
            raise ValueError(
                f"No ranker registered for model type '{model_type}'. "
                f"Valid types: {[t.value for t in ModelType]}"
            )

    @staticmethod
    def registered_rankers() -> List[ModelType]:
        """
        Returns all currently registered ModelType values.
        """
        return list(ModelType)
