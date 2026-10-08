"""
Training curve rendering — receives pre-computed metric history dicts.
No training logic here; only matplotlib rendering.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt
from feedrankai.app.utils.io import ensure_dir


def _save_figure(output_path: str) -> None:
    ensure_dir(str(Path(output_path).parent))
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_loss_curve(
    train_losses: List[float],
    val_losses: List[float],
    output_path: str,
    title: str = "Training Loss",
) -> None:
    """Renders train vs. validation loss over epochs."""
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train Loss", marker="o")
    ax.plot(epochs, val_losses, label="Val Loss", marker="s", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    _save_figure(output_path)


def plot_metric_curves(
    metric_history: Dict[str, List[float]],
    output_path: str,
    title: str = "Metric Curves",
) -> None:
    """
    Renders multiple metric series on one axes.

    Args:
        metric_history: Dict of metric_name -> [value_per_epoch], e.g.
                        {"NDCG@10": [0.4, 0.5, 0.6], "Precision@10": [...]}
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, values in metric_history.items():
        ax.plot(range(1, len(values) + 1), values, label=name, marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    _save_figure(output_path)


def plot_benchmark_bar(
    benchmark_df: Any,
    metric_col: str,
    output_path: str,
    title: Optional[str] = None,
) -> None:
    """
    Renders a horizontal bar chart comparing models on a single metric.

    Args:
        benchmark_df: The DataFrame produced by Benchmarker.generate_comparison_table().
        metric_col:   Column name from BENCHMARK_COLUMNS to plot.
    """
    import pandas as pd
    df = benchmark_df.copy()
    df = df[df[metric_col] != "—"]
    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df.dropna(subset=[metric_col])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["Model"], df[metric_col])
    ax.set_xlabel(metric_col)
    ax.set_title(title or f"Model Comparison — {metric_col}")
    _save_figure(output_path)
