"""
Evaluation Script.

Algorithm:
1. Loads the specified trained model from the ModelRegistry.
2. Loads the test data from data/raw/ and processes it via the Feature Pipeline.
3. Evaluates the model using Evaluator (calculating NDCG, RMSE, etc.).
4. If `--explain` is passed, runs SHAP explainability and saves summary plots to the model's directory.

Time Complexity: O(N) inference + O(N log N) sorting for evaluation.
SHAP generation is O(T * L * D^2) if activated.

Why this approach:
Separating evaluation from training allows us to re-evaluate older models on newer datasets 
(to detect concept drift) without retraining. Tying SHAP generation to the evaluation script 
allows data scientists to deep-dive into model behavior on demand.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd

from feedrankai.app.api.dependencies import get_model_registry, get_ranker_factory
from feedrankai.app.config.constants import ModelType
from feedrankai.app.config.settings import Settings
from feedrankai.app.config.logging import setup_logging
from feedrankai.app.features.pipeline import prepare_training_dataset
from feedrankai.app.evaluation.evaluator import Evaluator

logger = logging.getLogger("api")


def main() -> None:
    parser = argparse.ArgumentParser(description="Model Evaluation & Metrics Pipeline CLI")
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=[t.value for t in ModelType],
        help="Target model algorithm architecture type"
    )
    parser.add_argument(
        "--version",
        type=str,
        default="latest",
        help="Target model version identifier or tag"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw/",
        help="Directory containing test dataset"
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Flag triggering SHAP summary plots and explainability calculations"
    )
    args = parser.parse_args()

    settings = Settings()
    setup_logging(log_level_str=settings.log_level, log_dir=settings.logs_dir)

    model_enum = ModelType(args.model_type)
    logger.info(f"Initiating evaluation sequence for '{model_enum.value}' version '{args.version}'")

    # Load Model Registry
    registry = get_model_registry()
    try:
        version = args.version
        if version == "latest":
            version = registry.latest_version(model_enum)
            
        metadata = registry.get_model_metadata(model_enum, version=version)
        model_path = metadata["model_path"]
        config_data = metadata["config"]
        
        # Instantiate Ranker and Load
        ranker_factory = get_ranker_factory()
        model = ranker_factory.create(model_enum, config_data)
        model.load(model_path)
        logger.info(f"Successfully loaded model weights from {model_path}.")
    except Exception as e:
        logger.error(f"Failed to query or load model details: {e}")
        return

    # Load Data
    data_path = Path(args.data_dir)
    try:
        logger.info("Loading test datasets from disk...")
        users_df = pd.read_csv(data_path / "users.csv")
        posts_df = pd.read_csv(data_path / "posts.csv")
        interactions_df = pd.read_csv(data_path / "interactions.csv")
    except Exception as e:
        logger.error(f"Failed to load datasets. Error: {e}")
        return

    # Prepare features
    logger.info("Executing feature engineering pipeline...")
    X, y = prepare_training_dataset(interactions_df, users_df, posts_df)
    
    # Needs user_ids for grouping in evaluation
    user_ids = interactions_df["user_id"]

    # Evaluate
    logger.info("Running evaluation metrics...")
    evaluator = Evaluator()
    metrics = evaluator.evaluate_ranker(model, X, y, config_data, user_ids)
    
    # Save Report
    report_path = str(Path(model_path).parent / "eval_report.json")
    evaluator.generate_report(metrics, report_path)
    logger.info(f"Evaluation completed. Report saved to {report_path}")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v}")

    # Explainability
    if args.explain:
        logger.info("Computing explainability analytics and plotting SHAP importance graphs...")
        from feedrankai.app.explainability.shap_explainer import compute_shap_values, plot_shap_summary
        
        try:
            # SHAP is slow, compute on a sample
            X_sample = X.sample(min(1000, len(X)), random_state=42)
            shap_values = compute_shap_values(model.model, X_sample, config_data)
            
            out_plot = str(Path(model_path).parent / "shap_summary.png")
            plot_shap_summary(shap_values, X_sample, out_plot)
            logger.info(f"SHAP summary plot saved to {out_plot}")
        except Exception as e:
            logger.error(f"Explainability generation failed (is SHAP installed?): {e}")


if __name__ == "__main__":
    main()
