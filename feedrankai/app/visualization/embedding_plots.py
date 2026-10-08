"""
Embedding projection renderers using t-SNE and UMAP.

Algorithm:
1. `plot_tsne`: Applies sklearn's TSNE algorithm to reduce high-dimensional embeddings (e.g. 128D) 
   down to 2D for visualization. Scatters the points colored by categorical labels (e.g. Topics).
2. `plot_umap`: Applies the UMAP algorithm (if installed) to do the same.

Time Complexity:
- t-SNE: O(N^2) or O(N log N) with Barnes-Hut. Very slow for large N.
- UMAP: O(N log N) generally much faster and preserves global structure better than t-SNE.

Why this approach:
Projecting embeddings into 2D space allows data scientists to visually verify if the Semantic 
Retrieval model has successfully grouped similar topics together. If all labels are randomly mixed, 
the embedding space is poor.
"""

from pathlib import Path
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.manifold import TSNE
from feedrankai.app.utils.io import ensure_dir


def _save_figure(output_path: str) -> None:
    ensure_dir(str(Path(output_path).parent))
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_tsne(
    embeddings: np.ndarray,
    labels: List[str],
    output_path: str,
    title: str = "t-SNE Projection",
    config: Optional[dict] = None,
) -> None:
    """
    Run t-SNE on embeddings and scatter plot the 2-D result.
    """
    config = config or {}
    perplexity = config.get("perplexity", 30.0)
    n_iter = config.get("n_iter", 1000)
    
    # Run TSNE
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.scatterplot(
        x=embeddings_2d[:, 0], 
        y=embeddings_2d[:, 1], 
        hue=labels, 
        palette="viridis", 
        legend="full", 
        alpha=0.7,
        ax=ax
    )
    ax.set_title(title)
    # Move legend outside
    ax.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    _save_figure(output_path)


def plot_umap(
    embeddings: np.ndarray,
    labels: List[str],
    output_path: str,
    title: str = "UMAP Projection",
    config: Optional[dict] = None,
) -> None:
    """
    Run UMAP on embeddings and scatter plot the 2-D result.
    """
    try:
        import umap
    except ImportError:
        print("UMAP is not installed. Run `pip install umap-learn`. Skipping plot.")
        return
        
    config = config or {}
    n_neighbors = config.get("n_neighbors", 15)
    min_dist = config.get("min_dist", 0.1)
    
    # Run UMAP
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    embeddings_2d = reducer.fit_transform(embeddings)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.scatterplot(
        x=embeddings_2d[:, 0], 
        y=embeddings_2d[:, 1], 
        hue=labels, 
        palette="rocket", 
        legend="full", 
        alpha=0.7,
        ax=ax
    )
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    _save_figure(output_path)
