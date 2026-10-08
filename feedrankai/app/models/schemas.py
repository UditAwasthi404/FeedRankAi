from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from feedrankai.app.config.constants import (
    InteractionType,
    ModelType,
    RetrieverType,
)


class UserSchema(BaseModel):
    """
    Pydantic schema representing synthetic user metadata mapping.
    """
    id: str = Field(..., description="Unique user profile identity key")
    username: str
    age_group: str
    interests: List[str]
    activity_level: str
    created_at: datetime


class PostSchema(BaseModel):
    """
    Pydantic schema representing content metadata mapping.
    """
    id: str = Field(..., description="Unique post content identity key")
    author_id: str
    content_type: str
    category: str
    created_at: datetime


class InteractionSchema(BaseModel):
    """
    Pydantic schema tracking raw engagement actions.
    """
    user_id: str
    post_id: str
    interaction_type: InteractionType
    timestamp: datetime
    duration: float = Field(0.0, description="Dwell time duration inside the post in seconds")


class FeedItem(BaseModel):
    """
    Individually recommended content payload.
    """
    post_id: str
    score: float


class FeedRequest(BaseModel):
    """
    API payload for querying customized user Feeds.
    """
    user_id: str
    num_results: int = Field(20, ge=1, le=100)
    retriever_type: RetrieverType = RetrieverType.RANDOM
    ranker_type: ModelType = ModelType.RANDOM_FOREST


class FeedResponse(BaseModel):
    """
    Return payload serving ranked feeds.
    """
    user_id: str
    items: List[FeedItem]
    retriever_used: RetrieverType
    ranker_used: ModelType
    latency_ms: float


class ExperimentSummary(BaseModel):
    """
    Experiment Metadata summary payload for index dashboards.
    """
    experiment_id: str
    config: Dict[str, Any]
    metrics: Dict[str, Any]


class ModelVersionInfo(BaseModel):
    """
    Version details from the Model Registry.
    """
    model_type: ModelType
    version: str
    metrics: Dict[str, Any]
    config: Dict[str, Any]


class BenchmarkResult(BaseModel):
    """
    Result metrics mapping comparisons across model runs.
    """
    model_type: ModelType
    metrics: Dict[str, Any]
    training_time: float
    inference_time: float


class HealthResponse(BaseModel):
    """
    Status metrics monitoring check response.
    """
    status: str
    version: str
    uptime: str
