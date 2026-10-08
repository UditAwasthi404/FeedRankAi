"""
Hybrid Retriever Implementation.

Algorithm:
The `HybridRetriever` acts as a composite or ensemble retriever.
1. It maintains multiple underlying retrievers (e.g., FAISS for semantic similarity 
   and Random for serendipity/exploration).
2. `retrieve`: Takes a request for `k` items. It delegates requests to its sub-retrievers 
   based on configured ratios (e.g. 80% FAISS, 20% Random).
3. It deduplicates the combined results and returns exactly `k` candidate posts.

Time Complexity:
- Build: O(Build_FAISS) + O(Build_Random)
- Retrieve: O(Retrieve_FAISS) + O(Retrieve_Random) + O(k * log(k)) for deduplication. 
  Since k is small (e.g. 200), the overhead is negligible.

Why this approach:
Pure semantic retrieval (FAISS alone) creates "filter bubbles" where users only see 
content identical to what they already like. A Hybrid approach injects exploratory content, 
allowing the system to discover new user interests and prevent feed stagnation. This is 
a hallmark of real-world production systems (like TikTok's exploration algorithms).
"""

from typing import Any, Dict, List
import numpy as np

from feedrankai.app.retrieval.base_retriever import BaseRetriever


class HybridRetriever(BaseRetriever):
    """
    Candidate retrieval combining multiple underlying strategies (e.g., Vector + Random).
    """
    def __init__(self, retrievers: List[BaseRetriever], weights: List[float]):
        """
        Args:
            retrievers: List of instantiated BaseRetriever objects.
            weights: List of floats representing the proportion of candidates 
                     each retriever should contribute. Should sum to 1.0.
        """
        if len(retrievers) != len(weights):
            raise ValueError("Number of retrievers must match number of weights.")
        
        self.retrievers = retrievers
        
        # Normalize weights to ensure they sum to 1.0
        total_weight = sum(weights)
        self.weights = [w / total_weight for w in weights]

    def build_index(self, post_embeddings: np.ndarray, post_ids: List[str], config: Dict[str, Any]) -> None:
        """
        Delegates index building to all child retrievers.
        """
        for retriever in self.retrievers:
            retriever.build_index(post_embeddings, post_ids, config)

    def retrieve(
        self, 
        user_id: str, 
        user_features: Any, 
        k: int, 
        config: Dict[str, Any]
    ) -> List[str]:
        """
        Queries all retrievers, allocates slots based on weights, and deduplicates.
        """
        final_candidates = []
        seen = set()
        
        for retriever, weight in zip(self.retrievers, self.weights):
            # Calculate how many items this retriever should provide
            # We request slightly more (k_req) to account for overlap/deduplication
            k_req = int(np.ceil(k * weight * 1.5))
            
            # Sub-retrievers might not need user_features (like random), but we pass them anyway
            candidates = retriever.retrieve(user_id, user_features, k_req, config)
            
            # Deduplicate and add to final list
            added_from_this_retriever = 0
            target_count = int(np.ceil(k * weight))
            
            for post_id in candidates:
                if post_id not in seen:
                    final_candidates.append(post_id)
                    seen.add(post_id)
                    added_from_this_retriever += 1
                    
                if added_from_this_retriever >= target_count:
                    break
                    
        # If we have too many due to ceiling math, truncate
        return final_candidates[:k]

    def save(self, path: str) -> None:
        """
        Serialize all child retrievers.
        """
        for i, retriever in enumerate(self.retrievers):
            retriever.save(f"{path}_child_{i}")

    def load(self, path: str) -> None:
        """
        Restore all child retrievers.
        """
        for i, retriever in enumerate(self.retrievers):
            retriever.load(f"{path}_child_{i}")
