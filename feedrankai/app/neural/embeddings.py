from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from feedrankai.app.utils.io import ensure_dir


class EmbeddingStore:
    """
    Infrastructure for persisting and loading embedding matrices to/from disk.
    Compute logic is left as TODO — only IO is implemented here.
    """

    def __init__(self, store_path: str) -> None:
        self.store_path = Path(store_path)
        ensure_dir(str(self.store_path))

    def save(self, name: str, embeddings: np.ndarray) -> None:
        """Saves embedding matrix as a .npy file."""
        np.save(str(self.store_path / f"{name}.npy"), embeddings)

    def load(self, name: str) -> np.ndarray:
        """Loads embedding matrix from a .npy file."""
        path = self.store_path / f"{name}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Embedding file not found: {path}")
        return np.load(str(path))

    def list_embeddings(self) -> List[str]:
        """Returns names of all saved embedding matrices."""
        return [f.stem for f in self.store_path.glob("*.npy")]


def compute_embeddings(
    texts: List[str],
    model_name: str,
    config: Dict[str, Any],
) -> np.ndarray:
    """
    TODO:
    Use sentence-transformers (or a custom model) to encode texts into dense vectors.
    model_name and batch_size should come from config dict — no hardcoded values.
    """
    raise NotImplementedError(
        "compute_embeddings is not implemented. "
        "Load a SentenceTransformer model from config and encode texts."
    )
