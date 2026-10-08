from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from feedrankai.app.config.constants import (
    InteractionType,
    ModelType,
    RetrieverType,
)


@dataclass
class User:
    """
    Internal domain representation of synthetic user profiles.
    """
    id: str
    username: str
    age_group: str
    interests: List[str] = field(default_factory=list)
    activity_level: str = "medium"


@dataclass
class Post:
    """
    Internal domain representation of synthetic post content items.
    """
    id: str
    author_id: str
    content_type: str
    category: str
    engagement_stats: Dict[str, float] = field(default_factory=dict)


@dataclass
class Interaction:
    """
    Internal domain representation of individual interaction activities.
    """
    user_id: str
    post_id: str
    interaction_type: InteractionType
    timestamp: datetime
    duration: float = 0.0
    context: Dict[str, str] = field(default_factory=dict)


@dataclass
class CandidateSet:
    """
    Result wrapper representing retrieval stage candidate arrays.
    """
    user_id: str
    post_ids: List[str]
    scores: List[float]
    retriever_type: RetrieverType


@dataclass
class RankedItem:
    """
    A single scored item returned by a ranker.
    post_id is the content identifier; score is the model's predicted engagement probability.
    """
    post_id: str
    score: float


@dataclass
class RankedFeed:
    """
    Result wrapper representing a ranked list of items for a user.
    """
    user_id: str
    items: List[RankedItem] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    """
    Settings mapping configuration profiles.
    """
    name: str
    model_type: ModelType
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    data_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkRun:
    """
    Aggregate comparisons tracking execution benchmarks.
    """
    model_type: ModelType
    metrics: Dict[str, float]
    training_time_seconds: float
    inference_time_seconds: float

