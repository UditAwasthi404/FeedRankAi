"""
Neural Ranker Adapter.

Algorithm:
The `NeuralRanker` acts as an adapter bridging the `BaseRanker` generic interface with the 
highly specific PyTorch `TwoTowerModel` and `NeuralTrainer`.
1. `train`: Converts pandas DataFrames into PyTorch `TensorDataset` and `DataLoader`. 
   It slices the unified feature dataframe back into separate User and Item feature matrices 
   (required by the Two-Tower architecture). It then delegates to `NeuralTrainer.train()`.
2. `predict`: Similar data conversion, delegates to `NeuralTrainer.evaluate()`.
3. `rank`: Scores candidate items via the model.

Time Complexity:
- Data conversion: O(N) to convert DataFrames to Tensors.
- Forward pass: O(L) where L is model complexity.

Why this approach:
The Adapter pattern is critical here. If we exposed PyTorch tensors directly in our API 
endpoints or feature pipeline, we couldn't easily swap to XGBoost (which expects pandas/numpy). 
By confining the tensor logic to this adapter, the rest of the system remains entirely agnostic 
to the underlying mathematical framework.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from feedrankai.app.models.domain import RankedFeed, RankedItem
from feedrankai.app.ranking.base_ranker import BaseRanker
from feedrankai.app.neural.tower_model import TwoTowerModel
from feedrankai.app.neural.trainer import NeuralTrainer


class NeuralRanker(BaseRanker):
    """
    Adapter wrapping PyTorch neural architectures behind the generic BaseRanker interface.
    """
    def __init__(self):
        self.model = None
        self.user_cols = []
        self.item_cols = []
        self.config = {}

    def _prepare_dataloader(self, X: pd.DataFrame, y: pd.Series = None, batch_size: int = 64, shuffle: bool = False) -> DataLoader:
        """
        Converts unified pandas dataframe into separate user/item PyTorch tensors.
        """
        # In a real system, you'd have an explicit registry of which columns belong to which tower.
        # Here we use a heuristic based on the suffixes applied by UserItemCombiner.
        self.user_cols = [c for c in X.columns if not c.endswith("_post")]
        self.item_cols = [c for c in X.columns if c.endswith("_post")]
        
        user_tensor = torch.tensor(X[self.user_cols].values, dtype=torch.float32)
        item_tensor = torch.tensor(X[self.item_cols].values, dtype=torch.float32)
        
        if y is not None:
            labels_tensor = torch.tensor(y.values, dtype=torch.float32)
            dataset = TensorDataset(user_tensor, item_tensor, labels_tensor)
        else:
            # Dummy labels for inference
            dummy = torch.zeros(len(X), dtype=torch.float32)
            dataset = TensorDataset(user_tensor, item_tensor, dummy)
            
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    def train(self, X: pd.DataFrame, y: pd.Series, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Construct DataLoaders and delegate to NeuralTrainer.
        """
        self.config = config
        nn_config = config.get("neural", {})
        batch_size = nn_config.get("batch_size", 64)
        
        # Prepare Data
        train_loader = self._prepare_dataloader(X, y, batch_size=batch_size, shuffle=True)
        
        # Instantiate Model
        user_dim = len(self.user_cols)
        item_dim = len(self.item_cols)
        self.model = TwoTowerModel(config, user_input_dim=user_dim, item_input_dim=item_dim)
        
        # Train
        trainer = NeuralTrainer(self.model, config)
        history = trainer.train(train_loader)
        
        return {
            "epochs_run": nn_config.get("epochs", 10),
            "final_loss": history["loss"][-1] if history["loss"] else None,
            "architecture": "TwoTower"
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Construct DataLoaders and run inference via NeuralTrainer.
        """
        if self.model is None:
            raise ValueError("Model not trained.")
            
        batch_size = self.config.get("neural", {}).get("batch_size", 64)
        test_loader = self._prepare_dataloader(X, batch_size=batch_size, shuffle=False)
        
        trainer = NeuralTrainer(self.model, self.config)
        predictions = trainer.evaluate(test_loader)
        
        return np.array(predictions)

    def rank(
        self,
        user_id: str,
        candidates: List[str],
        features: pd.DataFrame,
    ) -> RankedFeed:
        """
        Score candidate items and sort.
        """
        if features.empty:
            return RankedFeed(user_id=user_id, items=[])

        scores = self.predict(features)
        
        ranked_items = []
        for i, post_id in enumerate(candidates):
            ranked_items.append(
                RankedItem(post_id=post_id, score=float(scores[i]))
            )
            
        ranked_items.sort(key=lambda x: x.score, reverse=True)
        return RankedFeed(user_id=user_id, items=ranked_items)

    def save(self, path: str) -> None:
        """
        Saves the PyTorch state_dict to disk.
        """
        if self.model is None:
            raise ValueError("Cannot save untrained model.")
        
        # We save the state dict and the dimensions needed to reconstruct it
        save_dict = {
            "state_dict": self.model.state_dict(),
            "user_dim": len(self.user_cols),
            "item_dim": len(self.item_cols),
            "user_cols": self.user_cols,
            "item_cols": self.item_cols,
            "config": self.config
        }
        torch.save(save_dict, f"{path}.pt")

    def load(self, path: str) -> None:
        """
        Restores the PyTorch model from disk.
        """
        save_dict = torch.load(f"{path}.pt")
        
        self.user_cols = save_dict["user_cols"]
        self.item_cols = save_dict["item_cols"]
        self.config = save_dict["config"]
        
        self.model = TwoTowerModel(
            self.config, 
            user_input_dim=save_dict["user_dim"], 
            item_input_dim=save_dict["item_dim"]
        )
        self.model.load_state_dict(save_dict["state_dict"])
        self.model.eval()

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Neural models do not naturally expose split importance like trees.
        In a real system, we would calculate Permutation Importance here, 
        but for the interface contract we return empty or stub values.
        """
        return {"neural_black_box": 0.0}
