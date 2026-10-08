from enum import Enum


class ModelType(str, Enum):
    """
    Supported ranking algorithms.
    """
    RANDOM_FOREST = "random_forest"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    NEURAL = "neural"


class RetrieverType(str, Enum):
    """
    Supported candidate retrieval methods.
    """
    RANDOM = "random"
    FAISS = "faiss"
    HYBRID = "hybrid"


class InteractionType(str, Enum):
    """
    Standard engagement features recorded during simulations.
    """
    IMPRESSION = "impression"
    CLICK = "click"
    LIKE = "like"
    SHARE = "share"
    COMMENT = "comment"
    SKIP = "skip"
