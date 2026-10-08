import pickle
from pathlib import Path
from typing import Any, Dict, Type
import torch
import torch.nn as nn
from feedrankai.app.utils.io import ensure_dir


def save_sklearn_model(model: Any, path: str) -> None:
    """
    Saves classic scikit-learn models, pipelines or estimators.
    """
    ensure_dir(str(Path(path).parent))
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_sklearn_model(path: str) -> Any:
    """
    Restores traditional models from disk using native pickling formats.
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def save_torch_model(model: nn.Module, path: str) -> None:
    """
    Serializes state dictionaries for PyTorch models.
    """
    ensure_dir(str(Path(path).parent))
    torch.save(model.state_dict(), path)


def load_torch_model(model_class: Type[nn.Module], path: str, **kwargs: Any) -> nn.Module:
    """
    Loads saved state maps into newly initialized torch network structures.
    """
    model = model_class(**kwargs)
    # CPU mapping by default to prevent CUDA compatibility problems
    model.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
    model.eval()
    return model


def save_checkpoint(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    metrics: Dict[str, Any],
    path: str
) -> None:
    """
    Snapshots intermediate training markers.
    """
    ensure_dir(str(Path(path).parent))
    checkpoint_state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics
    }
    torch.save(checkpoint_state, path)


def load_checkpoint(path: str) -> Dict[str, Any]:
    """
    Retrieves full checkpoint dictionaries.
    """
    state: Dict[str, Any] = torch.load(path, map_location=torch.device("cpu"))
    return state
