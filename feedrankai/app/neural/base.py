from abc import ABC, abstractmethod
from typing import Any
import torch.nn as nn


class BaseNeuralModel(nn.Module, ABC):
    """
    Abstract base for all PyTorch neural architectures in FeedRankAI.
    All neural architectures inherit from this; adding a new architecture
    requires only subclassing and implementing forward().
    """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """
        Defines the forward pass of the model.
        """
        pass
