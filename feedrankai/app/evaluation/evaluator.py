"""
Model Evaluator.

Algorithm:
The `Evaluator` class orchestrates the execution of model inference and metric computation.
1. `evaluate_ranker`: Runs `predict` on the provided test dataset. It computes global regression 
   metrics (MAE, RMSE, R²) directly on the entire array. Then, it groups the data by `user_id` to 
   compute ranking metrics (NDCG@K, Precision@K, Recall@K, MRR) since ranking is inherently 
   a per-user context problem. It averages the per-user metrics to get global scores.
2. `generate_report`: Saves the metrics dictionary to disk as JSON.

Time Complexity:
- Inference: O(N) where N is number of test samples.
- Metric Grouping: O(U * P_u * log(P_u)) where U is users and P_u is posts per user. 
  Grouping and sorting is the most expensive part of offline evaluation.

Why this approach:
Evaluating a recommendation engine is fundamentally different from a standard classifier. 
A model might have terrible global RMSE but excellent NDCG because it correctly orders the items 
even if the absolute probability numbers are skewed. We compute both regression and ranking 
metrics to get a complete picture. Grouping by user is mandatory for NDCG/Precision/Recall.
"""

from typing import Any, Dict
import pandas as pd

from feedrankai.app.ranking.base_ranker import BaseRanker
from feedrankai.app.retrieval.base_retriever import BaseRetriever
from feedrankai.app.utils.io import write_json
from feedrankai.app.evaluation import metrics


class Evaluator:
    """
    Orchestrates evaluation of rankers and retrievers, generating comprehensive metric reports.
    """

    def evaluate_ranker(
        self,
        ranker: BaseRanker,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        config: Dict[str, Any],
        user_ids: pd.Series,
    ) -> Dict[str, Any]:
        """
        Evaluate a trained ranker on test data.
        Note: Requires user_ids series aligned with X_test to compute per-user metrics.
        """
        k = config.get("evaluation", {}).get("k", 10)
        
        # 1. Generate predictions
        y_pred = ranker.predict(X_test)
        y_true = y_test.values
        
        # 2. Compute global regression metrics
        results = {
            "MAE": metrics.mae(y_true, y_pred),
            "RMSE": metrics.rmse(y_true, y_pred),
            "R2": metrics.r_squared(y_true, y_pred),
        }
        
        # 3. Compute per-user ranking metrics
        # We need to group predictions and true labels by user_id
        df = pd.DataFrame({
            "user_id": user_ids.values,
            "y_true": y_true,
            "y_pred": y_pred
        })
        
        user_metrics = {"ndcg": [], "precision": [], "recall": [], "mrr": []}
        
        for _, group in df.groupby("user_id"):
            u_true = group["y_true"].tolist()
            u_pred = group["y_pred"].tolist()
            
            # Only compute ranking metrics if the user actually liked something (avoid div by zero)
            if sum(u_true) > 0:
                user_metrics["ndcg"].append(metrics.ndcg_at_k(u_true, u_pred, k))
                user_metrics["precision"].append(metrics.precision_at_k(u_true, u_pred, k))
                user_metrics["recall"].append(metrics.recall_at_k(u_true, u_pred, k))
                user_metrics["mrr"].append(metrics.mrr(u_true, u_pred))

        # 4. Average per-user metrics
        if user_metrics["ndcg"]:
            results[f"NDCG@{k}"] = sum(user_metrics["ndcg"]) / len(user_metrics["ndcg"])
            results[f"Precision@{k}"] = sum(user_metrics["precision"]) / len(user_metrics["precision"])
            results[f"Recall@{k}"] = sum(user_metrics["recall"]) / len(user_metrics["recall"])
            results["MRR"] = sum(user_metrics["mrr"]) / len(user_metrics["mrr"])
        else:
            results[f"NDCG@{k}"] = 0.0
            results[f"Precision@{k}"] = 0.0
            results[f"Recall@{k}"] = 0.0
            results["MRR"] = 0.0
            
        return results

    def evaluate_retriever(
        self,
        retriever: BaseRetriever,
        test_data: pd.DataFrame,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Retriever evaluation looks at Hit Rate and Recall at a much higher K (e.g. 100).
        """
        k = config.get("evaluation", {}).get("retrieval_k", 100)
        
        # TODO: Implement full retriever evaluation loop based on real vector DB states
        # For now, return a basic stub metric shape.
        return {
            f"HitRate@{k}": 0.0,
            f"Recall@{k}": 0.0
        }

    def generate_report(self, metrics_dict: Dict[str, Any], output_path: str) -> None:
        """
        Saves the metrics dict as metrics.json.
        """
        write_json(metrics_dict, output_path)
