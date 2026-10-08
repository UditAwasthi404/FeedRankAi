"""
General-purpose plotting utilities. All functions save figures to output_path.
No ML computation here — only rendering of pre-computed data.
"""
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from feedrankai.app.utils.io import ensure_dir


def _save_figure(output_path: str) -> None:
    ensure_dir(str(Path(output_path).parent))
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_distribution(
    data: pd.DataFrame,
    column: str,
    title: str,
    output_path: str,
    kde: bool = True,
) -> None:
    """Renders a histogram (with optional KDE) for the specified column."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data[column], kde=kde, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    _save_figure(output_path)


def plot_correlation_matrix(df: pd.DataFrame, output_path: str) -> None:
    """Renders a heatmap of pairwise Pearson correlations for numeric columns."""
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.select_dtypes(include="number").corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Matrix")
    _save_figure(output_path)


def plot_confusion_matrix(
    y_true: list,
    y_pred: list,
    output_path: str,
    labels: Optional[list] = None,
) -> None:
    """Renders a labelled confusion matrix heatmap."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    _save_figure(output_path)
