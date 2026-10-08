"""
Random Retriever Implementation.

Algorithm:
1. `build_index`: Takes a list of post IDs and stores them in memory.
2. `retrieve`: Uses Python's `random.sample` to uniformly sample `k` posts from the stored list.

Time Complexity:
- Build: O(N) where N is number of posts (creating a copy of the list).
- Retrieve: O(k) for sampling k elements.

Why this approach:
A random retriever serves two purposes:
1. It acts as a baseline to prove that other retrievers (like FAISS) are actually learning something.
2. It can be used as a component inside a HybridRetriever to inject serendipity (exploration) 
   into the feed, ensuring users aren't trapped in filter bubbles.
"""

import random
import pickle
from typing import Any, Dict, List
import numpy as np

from feedrankai.app.retrieval.base_retriever import BaseRetriever


class RandomRetriever(BaseRetriever):
    """
    Baseline candidate retrieval returning uniform random samples.
    """
    def __init__(self):
        self.post_ids: List[str] = []

    def build_index(self, post_embeddings: np.ndarray, post_ids: List[str], config: Dict[str, Any]) -> None:
        """
        Stores the post IDs. Embeddings are ignored since retrieval is random.
        """
        if not post_ids:
            raise ValueError("post_ids cannot be empty.")
        self.post_ids = list(post_ids)

    def retrieve(
        self, 
        user_id: str, 
        user_features: Any, 
        k: int, 
        config: Dict[str, Any]
    ) -> List[str]:
        """
        Returns k random post IDs.
        """
        if not self.post_ids:
            raise ValueError("Index not built. Call build_index() first.")
            
        # Ensure we don't sample more than exists
        sample_size = min(k, len(self.post_ids))
        return random.sample(self.post_ids, sample_size)

    def save(self, path: str) -> None:
        """
        Serialize the list of post IDs to disk.
        """
        if not self.post_ids:
            raise ValueError("Cannot save an empty index.")
        with open(f"{path}.pkl", "wb") as f:
            pickle.dump(self.post_ids, f)

    def load(self, path: str) -> None:
        """
        Restore the list of post IDs from disk.
        """
        with open(f"{path}.pkl", "rb") as f:
            self.post_ids = pickle.load(f)
