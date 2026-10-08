"""
Multi-Model Benchmarking.

Algorithm:
The `Benchmarker` loads previously trained models from the Model Registry,
runs inference on the test set, evaluates them, and generates a comparison report.

Time Complexity:
- O(M * I) where M is the number of models and I is inference/evaluation time.

Why this approach:
Training is already handled by `train.py`. Benchmarking should only compare
already-trained models under identical evaluation conditions.
"""

import os
import time
from typing import Any, Dict

import pandas as pd

from feedrankai.app.api.dependencies import get_model_registry
from feedrankai.app.config.constants import ModelType
from feedrankai.app.evaluation.evaluator import Evaluator
from feedrankai.app.ranking.ranker_factory import RankerFactory
from feedrankai.app.utils.io import write_json


BENCHMARK_COLUMNS = [
    "Model",
    "Training Time (s)",
    "Inference Time (s)",
    "MAE",
    "RMSE",
    "R2",
    "Precision@10",
    "Recall@10",
    "NDCG@10",
]


class Benchmarker:

    def __init__(
        self,
        ranker_factory: RankerFactory,
        evaluator: Evaluator,
        config: Dict[str, Any],
    ) -> None:

        self.ranker_factory = ranker_factory
        self.evaluator = evaluator
        self.config = config
        self.registry = get_model_registry()

    def run_benchmark(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        user_ids_test: pd.Series,
    ) -> Dict[str, Any]:

        results = {}

        models = [
            ModelType.RANDOM_FOREST,
            ModelType.XGBOOST,
            ModelType.LIGHTGBM,
        ]

        for model_type in models:

            print(f"\nEvaluating {model_type.value}...")

            try:

                version = self.registry.latest_version(model_type)

                metadata = self.registry.get_model_metadata(
                    model_type=model_type,
                    version=version,
                )

                model = self.ranker_factory.create(
                    model_type,
                    metadata["config"],
                )

                model.load(
                    metadata["model_path"]
                )

                start = time.perf_counter()

                _ = model.predict(X_test)

                inference_time = (
                    time.perf_counter() - start
                )

                metrics = self.evaluator.evaluate_ranker(
                    ranker=model,
                    X_test=X_test,
                    y_test=y_test,
                    config=metadata["config"],
                    user_ids=user_ids_test,
                )

                metrics["Training Time (s)"] = metadata.get(
                    "metrics",
                    {},
                ).get(
                    "training_time_s",
                    "N/A",
                )

                metrics["Inference Time (s)"] = round(
                    inference_time,
                    3,
                )

                results[model_type.value] = metrics

            except Exception as e:

                print(f"Failed: {e}")

                results[model_type.value] = {
                    "Error": str(e)
                }

        return results

    def generate_comparison_table(
        self,
        results: Dict[str, Any],
    ) -> pd.DataFrame:

        rows = []

        for model_name, metrics in results.items():

            row = {
                "Model": model_name
            }

            for col in BENCHMARK_COLUMNS[1:]:

                row[col] = metrics.get(
                    col,
                    "—",
                )

            rows.append(row)

        return pd.DataFrame(
            rows,
            columns=BENCHMARK_COLUMNS,
        )

    def save_benchmark_report(
        self,
        results: Dict[str, Any],
        output_path: str,
    ) -> None:

        write_json(
            results,
            output_path,
        )

        csv_path = (
            os.path.splitext(output_path)[0]
            + ".csv"
        )

        self.generate_comparison_table(
            results
        ).to_csv(
            csv_path,
            index=False,
        )