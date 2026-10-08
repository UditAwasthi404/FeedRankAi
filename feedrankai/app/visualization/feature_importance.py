"""
Feature importance bar chart renderers.
Receives pre-computed importance dicts from explainability/feature_importance.py.
No computation here — only plotting.
"""
from pathlib import Path
from typing import Dict
import matplotlib.pyplot as plt
from feedrankai.app.utils.io import ensure_dir
import pandas as pd
import seaborn as sns

def _save_figure(output_path: str) -> None:
    ensure_dir(str(Path(output_path).parent))
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_importance(
    importances: Dict[str, float],
    output_path: str,
    title: str = "Feature Importance",
    top_n: int = 20,
) -> None:
    """
    Renders a horizontal bar chart of feature importances sorted descending.

    Args:
        importances: Dict of feature_name -> importance_score.
        top_n:       Number of top features to display.
    """
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, scores = zip(*sorted_items) if sorted_items else ([], [])

    fig, ax = plt.subplots(figsize=(8, max(4, len(features) * 0.35)))
    ax.barh(list(features)[::-1], list(scores)[::-1])
    ax.set_xlabel("Importance Score")
    ax.set_title(title)
    _save_figure(output_path)


def plot_feature_importance_comparison(
    models: Dict[str, Dict[str, float]],
    output_path: str,
    top_n: int = 15,
) -> None:
    """
    Renders a grouped bar chart comparing feature importances across multiple models.

    Args:
        models: Dict of model_name -> {feature_name -> score}.
    """
    

    # Build long-form DataFrame
    records = []
    for model_name, importances in models.items():
        for feat, score in importances.items():
            records.append({"Model": model_name, "Feature": feat, "Score": score})
    df = pd.DataFrame(records)

    # Use only top_n features by average score
    top_feats = (
        df.groupby("Feature")["Score"].mean()
        .nlargest(top_n)
        .index
    )
    df = df[df["Feature"].isin(top_feats)]

    fig, ax = plt.subplots(figsize=(12, max(5, top_n * 0.4)))
    sns.barplot(data=df, y="Feature", x="Score", hue="Model", ax=ax, orient="h")
    ax.set_title("Feature Importance Comparison")
    ax.legend(loc="lower right")
    _save_figure(output_path)
