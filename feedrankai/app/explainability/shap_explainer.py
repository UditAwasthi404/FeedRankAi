"""
SHAP-based Explainability Wrappers.

Algorithm:
1. `compute_shap_values`: Initializes the correct SHAP explainer based on the model architecture. 
   Uses `TreeExplainer` for Random Forest, XGBoost, and LightGBM because it leverages 
   tree structure for O(T * D * L^2) exact SHAP value computation instead of exponential time.
2. `plot_shap_summary`: Generates a dot or bar plot showing global feature importance and 
   directional impact (e.g. "High 'Quality Score' pushes prediction higher").
3. `plot_waterfall`: Generates a local explanation for a single user-post prediction, 
   breaking down exactly which features contributed to the final score.

Time Complexity:
- TreeExplainer: O(T * L * D^2) where T is trees, L is leaves, D is depth. Very fast for trees.
- DeepExplainer (Neural): Much slower, requires background dataset.
- Plotting: O(N * F) where N is samples and F is features.

Why this approach:
SHAP (SHapley Additive exPlanations) is the gold standard for ML interpretability. 
Unlike basic feature importance which only tells you *what* is important, SHAP tells you 
*how* it is important (positive or negative impact) by distributing the prediction payout 
fairly among features using game theory. We save the plots as images so they can be 
served statically to the React dashboard.
"""

from pathlib import Path
from typing import Any, Dict
import pandas as pd
import matplotlib.pyplot as plt

try:
    import shap
except ImportError:
    shap = None

from feedrankai.app.utils.io import ensure_dir


def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    config: Dict[str, Any],
) -> Any:
    """
    Computes SHAP values using the appropriate Explainer.
    """
    if shap is None:
        raise ImportError("shap is not installed. Run `pip install shap`.")
        
    explainer_type = config.get("shap_explainer_type", "TreeExplainer")
    
    if explainer_type == "TreeExplainer":
        # TreeExplainer is heavily optimized for XGBoost, LightGBM, and RandomForest
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X)
        return shap_values
    elif explainer_type == "DeepExplainer":
        # Requires a background dataset for Neural Nets
        # Usually passed as a subset of X, e.g., X.sample(100)
        # Assuming model is PyTorch and X is a tensor for this branch
        background = X[:100] if len(X) > 100 else X
        explainer = shap.DeepExplainer(model, background)
        shap_values = explainer.shap_values(X)
        return shap_values
    else:
        # Fallback to model-agnostic KernelExplainer (very slow)
        background = shap.kmeans(X, 10)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X)
        return shap_values


def plot_shap_summary(
    shap_values: Any,
    X: pd.DataFrame,
    output_path: str,
    plot_type: str = "dot",
) -> None:
    """
    Renders and saves a global SHAP summary plot.
    """
    if shap is None:
        return
        
    ensure_dir(str(Path(output_path).parent))
    
    # SHAP modifies the current matplotlib figure
    plt.figure()
    
    shap.summary_plot(
        shap_values, 
        X, 
        plot_type=plot_type, 
        show=False
    )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_waterfall(
    shap_values: Any,
    index: int,
    output_path: str,
) -> None:
    """
    Renders and saves a local SHAP waterfall plot for a specific prediction index.
    """
    if shap is None:
        return
        
    ensure_dir(str(Path(output_path).parent))
    
    plt.figure()
    
    # Waterfall plot requires the new shap.Explanation object
    # If shap_values is an array (like from older APIs), this will throw.
    # We assume TreeExplainer returned an Explanation object.
    try:
        shap.plots.waterfall(shap_values[index], show=False)
    except Exception as e:
        print(f"Waterfall plot failed (likely incompatible shap object type): {e}")
        plt.close()
        return
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
