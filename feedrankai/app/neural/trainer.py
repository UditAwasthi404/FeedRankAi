"""
Neural Trainer Implementation.

Algorithm:
1. `train`: Iterates over the specified number of epochs. For each batch in the DataLoader, 
   runs the forward pass of the model, computes Binary Cross Entropy loss against the target 
   labels, computes gradients via backpropagation, and steps the Adam optimizer.
2. `evaluate`: Runs the model in `eval()` mode (disabling gradients/dropout) over the test set, 
   aggregates the predicted probabilities, and returns them for metric computation.

Time Complexity:
- O(E * B * (F + B_p)) where E is epochs, B is batches, F is forward pass cost, and B_p is backprop cost.

Why this approach:
Separating the training loop from the model definition (unlike Scikit-Learn's `.fit()`) is standard 
practice in PyTorch. It grants us explicit control over batching, device placement (CPU/GPU), 
optimizer scheduling, and gradient clipping. We use Adam as it generally provides the fastest 
convergence for recommendation tasks without heavy tuning of momentum.
"""

from typing import Any, Dict, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from feedrankai.app.neural.base import BaseNeuralModel


class NeuralTrainer:
    """
    Manages training and evaluation lifecycle for PyTorch models.
    """

    def __init__(self, model: BaseNeuralModel, config: Dict[str, Any]) -> None:
        self.model = model
        self.config = config
        
        nn_config = config.get("neural", {})
        learning_rate = nn_config.get("learning_rate", 0.001)
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Binary Cross Entropy is standard for predicting CTR (Click Through Rate) or Likes [0, 1]
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def train(self, train_loader: DataLoader) -> Dict[str, Any]:
        """
        Executes the training loop across all epochs.
        """
        nn_config = self.config.get("neural", {})
        epochs = nn_config.get("epochs", 10)
        
        history = {"loss": []}
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            batches = 0
            
            for user_features, item_features, labels in train_loader:
                # Move to device
                user_features = user_features.to(self.device)
                item_features = item_features.to(self.device)
                labels = labels.to(self.device).float()
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(user_features, item_features)
                
                # Compute loss
                loss = self.criterion(outputs, labels)
                
                # Backward pass and optimize
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                batches += 1
                
            avg_loss = epoch_loss / max(1, batches)
            history["loss"].append(avg_loss)
            print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")
            
        return history

    def evaluate(self, test_loader: DataLoader) -> List[float]:
        """
        Runs inference over a dataloader without computing gradients.
        Returns the raw probability predictions for external evaluation.
        """
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for user_features, item_features, _ in test_loader:
                user_features = user_features.to(self.device)
                item_features = item_features.to(self.device)
                
                outputs = self.model(user_features, item_features)
                # Move to CPU and convert to standard python floats
                predictions.extend(outputs.cpu().numpy().tolist())
                
        return predictions
