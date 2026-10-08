"""
FAISS Vector Retriever Implementation.

Algorithm:
1. `build_index`: Takes a matrix of post embeddings and their corresponding IDs. 
   Normalises the embeddings to unit length (for Cosine Similarity) and adds them 
   to a Flat L2 FAISS index. FAISS inner product on normalized vectors is exactly cosine similarity.
2. `retrieve`: Takes a user's embedding (e.g. average of their liked posts, or from a Two-Tower model), 
   normalises it, and performs a K-Nearest Neighbors (KNN) search on the index.
3. Serialization: Uses FAISS native `write_index` and `read_index`.

Time Complexity:
- Build: O(N * D) to add N vectors of dimension D.
- Retrieve: O(N * D) for a Flat index. (Could be O(log(N)) if we used HNSW or IVFFlat, but Flat 
  is exact and sufficient for <1M posts).

Why this approach:
Vector retrieval is the industry standard for the "Candidate Generation" phase. 
Evaluating millions of items with a heavy Ranker (like XGBoost or Neural Net) is computationally 
impossible. FAISS rapidly filters millions of items down to ~500 highly relevant candidates 
using fast C++ dot product operations.
"""

from typing import Any, Dict, List
import numpy as np

# We wrap faiss in a try-except to avoid crashing if it's not installed,
# though it is required for this specific retriever to function.
try:
    import faiss
except ImportError:
    faiss = None

from feedrankai.app.retrieval.base_retriever import BaseRetriever


class FAISSRetriever(BaseRetriever):
    """
    Candidate retrieval using FAISS vector similarity search.
    """
    def __init__(self):
        self.index = None
        self.id_map = {} # Maps faiss internal integer ID to original string/int Post ID

    def build_index(self, post_embeddings: np.ndarray, post_ids: List[str], config: Dict[str, Any]) -> None:
        """
        Constructs a FAISS index from item embeddings.
        """
        if faiss is None:
            raise ImportError("faiss-cpu is not installed. Run `pip install faiss-cpu`.")
            
        if len(post_embeddings) == 0:
            raise ValueError("Empty embeddings array provided.")
            
        dimension = post_embeddings.shape[1]
        
        # We use IndexFlatIP (Inner Product) with normalized vectors to compute Cosine Similarity.
        # This is strictly better than L2 distance for text/categorical embeddings.
        self.index = faiss.IndexFlatIP(dimension)
        
        # FAISS requires float32
        embeddings_f32 = post_embeddings.astype('float32')
        
        # Normalize vectors for cosine similarity
        faiss.normalize_L2(embeddings_f32)
        
        # Add to index
        self.index.add(embeddings_f32)
        
        # Save mapping from FAISS contiguous IDs (0 to N-1) to original Post IDs
        self.id_map = {i: pid for i, pid in enumerate(post_ids)}

    def retrieve(
        self, 
        user_id: str, 
        user_features: Any, 
        k: int, 
        config: Dict[str, Any]
    ) -> List[str]:
        """
        Queries the index using the user's embedding vector.
        """
        if self.index is None:
            raise ValueError("FAISS index is not built. Call build_index() first.")
            
        # user_features must be a numpy array of shape (1, D)
        user_vector = np.array(user_features, dtype='float32')
        if len(user_vector.shape) == 1:
            user_vector = user_vector.reshape(1, -1)
            
        # Normalize the query vector
        faiss.normalize_L2(user_vector)
        
        # Search index
        # D is distances, I is indices
        D, I = self.index.search(user_vector, k)
        
        # Map internal indices back to post IDs
        candidate_ids = [self.id_map[idx] for idx in I[0] if idx != -1]
        return candidate_ids

    def save(self, path: str) -> None:
        """
        Serialize index to disk.
        """
        if self.index is None:
            raise ValueError("Cannot save empty FAISS index.")
        
        # Save the FAISS index
        faiss.write_index(self.index, f"{path}.index")
        
        # Save the ID mapping using numpy/pickle
        import pickle
        with open(f"{path}.idmap", "wb") as f:
            pickle.dump(self.id_map, f)

    def load(self, path: str) -> None:
        """
        Restore index from disk.
        """
        if faiss is None:
            raise ImportError("faiss-cpu is not installed.")
            
        self.index = faiss.read_index(f"{path}.index")
        
        import pickle
        with open(f"{path}.idmap", "rb") as f:
            self.id_map = pickle.load(f)
