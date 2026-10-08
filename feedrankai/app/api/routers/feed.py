"""
Recommendation Engine FastAPI Router.

Algorithm:
1. `generate_user_feed`: The core endpoint receiving a FeedRequest.
2. It loads raw user and post metadata (in a real system, from Redis/PostgreSQL, here from CSV).
3. It constructs the Retriever using `RetrieverFactory` and loads the pre-built index.
4. It calls `retriever.retrieve` to get top K candidate `post_id`s.
5. It loads the requested Ranker model from `ModelRegistry`.
6. It builds a feature matrix for the candidates using the `build_feature_pipeline`.
7. It calls `ranker.rank` to score the candidates and sort them.
8. It returns the top N items in the `FeedResponse`.

Time Complexity:
- Retrieval: O(K) where K is number of candidates retrieved (fast due to FAISS/Random).
- Feature Engineering: O(K) as we only build features for the candidates, not the whole DB.
- Ranking: O(K * Trees * Depth) for tree models, or O(K * Layers) for neural. 
Total latency should be strictly <100ms in production.

Why this approach:
This separates the two distinct phases of recommendation: Retrieval (fast, low accuracy, 
filters millions to hundreds) and Ranking (slow, high accuracy, scores hundreds to top 10). 
This two-stage architecture is the only way to scale personalization to millions of items.
"""

import time
import pandas as pd
from typing import List
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException

from feedrankai.app.api.dependencies import (
    get_ranker_factory,
    get_retriever_factory,
    get_model_registry,
    get_settings,
)
from feedrankai.app.config.constants import ModelType, RetrieverType
from feedrankai.app.models.schemas import FeedItem, FeedRequest, FeedResponse
from feedrankai.app.features.pipeline import build_feature_pipeline

router = APIRouter()

# Global cache for dataframes to simulate a fast key-value store (like Redis)
_DATA_CACHE = {}


def _get_data(data_dir: str):
    """Helper to load and cache datasets."""
    if "users" not in _DATA_CACHE:
        try:
            base_path = Path(data_dir)
            _DATA_CACHE["users"] = pd.read_csv(base_path / "users.csv")
            _DATA_CACHE["posts"] = pd.read_csv(base_path / "posts.csv")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load datasets: {e}. Run generate_data script.")
    return _DATA_CACHE["users"], _DATA_CACHE["posts"]


@router.post("", response_model=FeedResponse)
async def generate_user_feed(
    request: FeedRequest,
    settings=Depends(get_settings),
    ranker_factory=Depends(get_ranker_factory),
    retriever_factory=Depends(get_retriever_factory),
    registry=Depends(get_model_registry),
) -> FeedResponse:
    
    start_time = time.perf_counter()

    # Load Data (Simulating Redis/Database fetch)
    users_df, posts_df = _get_data("data/raw")
    
    if request.user_id not in users_df["user_id"].astype(str).values:
        # Fallback to random user if user doesn't exist to prevent hard crashes in demo
        user_row = users_df.iloc[0]
        request.user_id = str(user_row["user_id"])
    
    # ---------------------------------------------------------
    # Phase 1: Retrieval (Candidate Generation)
    # ---------------------------------------------------------
    try:
        retriever_config = settings.load_yaml_config("simulation.yaml")
        retriever = retriever_factory.create(request.retriever_type, retriever_config)
        
        # Load index based on type
        if request.retriever_type == RetrieverType.FAISS:
            index_path = "data/processed/faiss_index"
            retriever.load(index_path)
        elif request.retriever_type == RetrieverType.RANDOM:
            # We haven't serialized a random index in the script, so we build it dynamically here for the demo
            post_ids = posts_df["post_id"].astype(str).tolist()
            retriever.build_index(None, post_ids, {})
            
        # For simplicity, pass dummy user features to retriever since FAISS currently expects an embedding.
        # In a full system, you fetch the user's embedding here.
        import numpy as np
        dummy_user_emb = np.random.normal(size=(1, 128)).astype(np.float32)
        
        candidate_ids = retriever.retrieve(request.user_id, dummy_user_emb, k=100, config=retriever_config)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failure: {e}")

    # ---------------------------------------------------------
    # Phase 2: Feature Engineering (For Candidates Only)
    # ---------------------------------------------------------
    try:
        # Create a mock interaction dataframe simulating the user seeing these candidates right now
        interactions = []
        now = pd.Timestamp.now()
        for pid in candidate_ids:
            interactions.append({
                "user_id": int(request.user_id),
                "post_id": int(pid),
                "timestamp": now
            })
        interactions_df = pd.DataFrame(interactions)
        
        # Build features using our pipeline
        pipeline = build_feature_pipeline(users_df, posts_df)
        X_candidates = pipeline.fit_transform(interactions_df)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature engineering failure: {e}")

    # ---------------------------------------------------------
    # Phase 3: Ranking (Scoring Candidates)
    # ---------------------------------------------------------
    try:
        ranker_config = settings.load_yaml_config("default.yaml")
        ranker = ranker_factory.create(request.ranker_type, ranker_config)
        
        # Load latest model from registry
        try:
            version = registry.latest_version(request.ranker_type)
        except FileNotFoundError:
            raise ValueError(f"No trained model found for {request.ranker_type.value}. Run training script first.")
            
        # Build the model path from the registry directory convention
        model_path = str(registry.models_dir / request.ranker_type.value / version / "model")
        ranker.load(model_path)
        
        # Score and rank
        ranked_feed = ranker.rank(request.user_id, candidate_ids, X_candidates)
        
        # Take Top-N requested
        top_items = ranked_feed.items[:request.num_results]
        
        # Convert to Pydantic schema
        feed_items = [FeedItem(post_id=str(item.post_id), score=item.score) for item in top_items]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ranking failure: {e}")

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    return FeedResponse(
        user_id=request.user_id,
        items=feed_items,
        retriever_used=request.retriever_type,
        ranker_used=request.ranker_type,
        latency_ms=latency_ms
    )
