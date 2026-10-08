"""
Multi-Model Benchmarking Suite Script.

Algorithm:
1. Loads datasets.
2. Creates a fixed test split.
3. Builds features.
4. Loads already-trained models from the Model Registry.
5. Evaluates each model.
6. Saves benchmark results.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from feedrankai.app.api.dependencies import get_ranker_factory
from feedrankai.app.config.logging import setup_logging
from feedrankai.app.config.settings import Settings
from feedrankai.app.evaluation.benchmarking import Benchmarker
from feedrankai.app.evaluation.evaluator import Evaluator
from feedrankai.app.features.pipeline import prepare_training_dataset

logger = logging.getLogger("training")


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Multi-Model Benchmarking Suite CLI"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="default.yaml",
        help="Benchmark configuration file",
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory containing datasets",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/benchmark_results.json",
        help="Benchmark report output",
    )

    args = parser.parse_args()

    settings = Settings()

    setup_logging(
        log_level_str=settings.log_level,
        log_dir=settings.logs_dir,
    )

    logger.info("Initializing benchmark...")

    try:

        config_data = settings.load_yaml_config(
            args.config
        )

    except Exception as e:

        logger.error(
            f"Failed to load configuration: {e}"
        )

        return

    data_path = Path(args.data_dir)

    try:

        logger.info("Loading datasets...")

        users_df = pd.read_csv(
            data_path / "users.csv"
        )

        posts_df = pd.read_csv(
            data_path / "posts.csv"
        )

        interactions_df = pd.read_csv(
            data_path / "interactions.csv"
        )

    except Exception as e:

        logger.error(
            f"Dataset loading failed: {e}"
        )

        return

    logger.info("Creating evaluation split...")

    _, test_idx = train_test_split(
        interactions_df.index,
        test_size=0.20,
        random_state=42,
    )

    test_interactions = interactions_df.loc[
        test_idx
    ]

    logger.info("Preparing features...")

    X_test, y_test = prepare_training_dataset(
        test_interactions,
        users_df,
        posts_df,
    )

    user_ids_test = test_interactions["user_id"]

    ranker_factory = get_ranker_factory()

    evaluator = Evaluator()

    benchmarker = Benchmarker(
        ranker_factory,
        evaluator,
        config_data,
    )

    logger.info("Running benchmark...")

    results = benchmarker.run_benchmark(
        X_test,
        y_test,
        user_ids_test,
    )

    out_path = Path(args.output)

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    benchmarker.save_benchmark_report(
        results,
        str(out_path),
    )

    logger.info(
        f"Benchmark completed. Report saved to {out_path}"
    )

    df = benchmarker.generate_comparison_table(
        results
    )

    print("\nBenchmark Summary:\n")

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()