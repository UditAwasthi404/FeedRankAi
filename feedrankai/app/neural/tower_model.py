"""
Two-Tower Neural Recommendation Model.

Algorithm:
1. The `TwoTowerModel` maps user features and item features into a shared embedding space.
2. `user_tower`: A Multi-Layer Perceptron (MLP) taking numerical/categorical user features and 
   outputting a dense vector of size `embedding_dim`.
3. `item_tower`: A parallel MLP taking post features and outputting a dense vector of the same size.
4. `forward`: Passes inputs through respective towers, normalises the resulting vectors, and computes 
   the Dot Product (which is equivalent to Cosine Similarity on normalized vectors).

Time Complexity:
- Forward pass: O(L) where L is the number of parameters in the dense layers. Very fast (milliseconds).

Why this approach:
The Two-Tower architecture is the bedrock of modern deep learning retrieval and ranking (used heavily 
by YouTube and Instagram). Because the towers are independent, the item embeddings can be pre-computed 
offline (and stored in FAISS), while the user embedding is computed live. During ranking, we compute 
both live. This model captures non-linear feature interactions that Tree-based models struggle with.
"""

from typing import Any, Dict
import torch
import torch.nn as nn

from feedrankai.app.neural.base import BaseNeuralModel


class TwoTowerModel(BaseNeuralModel):
    """
    Two-tower architecture with a user tower and an item tower.
    Similarity score is computed between tower embeddings.
    """

    def __init__(self, config: Dict[str, Any], user_input_dim: int, item_input_dim: int) -> None:
        super().__init__()
        self.config = config
        
        # Read architecture params
        nn_config = config.get("neural", {})
        emb_dim = nn_config.get("embedding_dim", 32)
        hidden_dims = nn_config.get("hidden_dims", [128, 64])
        
        # Build User Tower
        user_layers = []
        in_dim = user_input_dim
        for h_dim in hidden_dims:
            user_layers.append(nn.Linear(in_dim, h_dim))
            user_layers.append(nn.ReLU())
            user_layers.append(nn.BatchNorm1d(h_dim)) # Stabilizes training
            in_dim = h_dim
        user_layers.append(nn.Linear(in_dim, emb_dim))
        self.user_tower = nn.Sequential(*user_layers)
        
        # Build Item Tower
        item_layers = []
        in_dim = item_input_dim
        for h_dim in hidden_dims:
            item_layers.append(nn.Linear(in_dim, h_dim))
            item_layers.append(nn.ReLU())
            item_layers.append(nn.BatchNorm1d(h_dim))
            in_dim = h_dim
        item_layers.append(nn.Linear(in_dim, emb_dim))
        self.item_tower = nn.Sequential(*item_layers)

    def forward(self, user_features: torch.Tensor, item_features: torch.Tensor) -> torch.Tensor:
        """
        Pass user and item features through their towers and compute cosine similarity.
        """
        # (batch_size, emb_dim)
        user_emb = self.user_tower(user_features)
        item_emb = self.item_tower(item_features)
        
        # Normalize embeddings to unit length
        # Using L2 norm ensures dot product equals cosine similarity [-1, 1]
        user_emb = torch.nn.functional.normalize(user_emb, p=2, dim=1)
        item_emb = torch.nn.functional.normalize(item_emb, p=2, dim=1)
        
        # Element-wise multiplication followed by sum across embedding dimension
        # Output is (batch_size,) representing similarity score
        similarity = torch.sum(user_emb * item_emb, dim=1)
        
        # Map from [-1, 1] cosine similarity to [0, 1] probability range using Sigmoid
        # This allows us to use Binary Cross Entropy Loss during training
        return torch.sigmoid(similarity)
