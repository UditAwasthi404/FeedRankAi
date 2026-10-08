import logging
import os
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from feedrankai.app.utils.io import (
    ensure_dir,
    read_json,
    write_json,
    write_yaml,
)


class ExperimentManager:
    """
    Manages filesystem-based experiment folders under 'experiments/'.
    Enforces automatic generation of logs, hyperparameter snapshots, metrics,
    and visual plots for every training pipeline run.
    """
    def __init__(self, experiments_dir: str = "./experiments") -> None:
        self.experiments_dir = Path(experiments_dir)
        ensure_dir(str(self.experiments_dir))

    def _get_next_experiment_id(self) -> str:
        """
        Auto-increments experiment runs: experiment_001, experiment_002, etc.
        """
        existing_runs = list(self.experiments_dir.glob("experiment_*"))
        if not existing_runs:
            return "experiment_001"
        
        run_numbers = []
        for run_path in existing_runs:
            name = run_path.name
            try:
                num = int(name.split("_")[1])
                run_numbers.append(num)
            except (IndexError, ValueError):
                continue

        next_num = max(run_numbers) + 1 if run_numbers else 1
        return f"experiment_{next_num:03d}"

    def create_experiment(self, name: str, config: Dict[str, Any]) -> Path:
        """
        Generates experiment layout:
        experiments/experiment_NNN/
        ├── config.yaml
        ├── metrics.json
        ├── training.log
        └── plots/
        """
        run_id = self._get_next_experiment_id()
        experiment_path = self.experiments_dir / run_id
        
        # Ensure experiment run folders and plots child subfolders exist
        ensure_dir(str(experiment_path))
        ensure_dir(str(experiment_path / "plots"))

        # Snapshot parameters configuration under config.yaml
        config_snapshot = config.copy()
        config_snapshot["experiment_id"] = run_id
        config_snapshot["experiment_name"] = name
        write_yaml(config_snapshot, str(experiment_path / "config.yaml"))

        # Initialize flat empty JSON metrics file
        write_json({}, str(experiment_path / "metrics.json"))

        return experiment_path

    def get_experiment_logger(self, experiment_id: str) -> logging.Logger:
        """
        Returns logger routing records directly into 'experiments/experiment_NNN/training.log'.
        """
        experiment_path = self.experiments_dir / experiment_id
        if not experiment_path.exists():
            raise FileNotFoundError(f"Experiment run '{experiment_id}' does not exist.")

        logger = logging.getLogger(f"experiment_{experiment_id}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()

        # Log file formatter
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s: %(message)s"
        )
        file_handler = logging.FileHandler(
            experiment_path / "training.log", encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger

    def log_metrics(self, experiment_id: str, metrics: Dict[str, Any]) -> None:
        """
        Appends or updates logged metrics inside metrics.json.
        """
        metrics_file = self.experiments_dir / experiment_id / "metrics.json"
        if not metrics_file.exists():
            current_metrics = {}
        else:
            try:
                current_metrics = read_json(str(metrics_file))
            except Exception:
                current_metrics = {}

        current_metrics.update(metrics)
        write_json(current_metrics, str(metrics_file))

    def log_artifact(self, experiment_id: str, name: str, data: Any) -> None:
        """
        Persists dynamic custom data outputs into the experiment run directory.
        """
        experiment_path = self.experiments_dir / experiment_id
        if not experiment_path.exists():
            raise FileNotFoundError(f"Experiment run '{experiment_id}' does not exist.")

        # If data is a pandas dataframe, save as Parquet format
        if isinstance(data, pd.DataFrame):
            data.to_parquet(experiment_path / f"{name}.parquet")
        else:
            # Fallback to general file writing
            with open(experiment_path / name, "wb") as f:
                import pickle
                pickle.dump(data, f)

    def get_experiment(self, experiment_id: str) -> Dict[str, Any]:
        """
        Reads configurations, metrics, and parameters of the experiment run.
        """
        experiment_path = self.experiments_dir / experiment_id
        if not experiment_path.exists():
            raise FileNotFoundError(f"Experiment run '{experiment_id}' does not exist.")

        config_data = {}
        metrics_data = {}

        config_file = experiment_path / "config.yaml"
        if config_file.exists():
            from feedrankai.app.utils.io import read_yaml
            config_data = read_yaml(str(config_file))

        metrics_file = experiment_path / "metrics.json"
        if metrics_file.exists():
            metrics_data = read_json(str(metrics_file))

        return {
            "experiment_id": experiment_id,
            "path": str(experiment_path),
            "config": config_data,
            "metrics": metrics_data
        }

    def list_experiments(self) -> List[Dict[str, Any]]:
        """
        Enumerates all experiment directories.
        """
        experiments = []
        for path in self.experiments_dir.glob("experiment_*"):
            if path.is_dir():
                try:
                    experiments.append(self.get_experiment(path.name))
                except Exception:
                    continue
        return sorted(experiments, key=lambda x: x["experiment_id"])

    def compare_experiments(self, experiment_ids: List[str]) -> pd.DataFrame:
        """
        Gathers metric results across specified runs returning a comparison table.
        """
        records = []
        for exp_id in experiment_ids:
            try:
                exp_data = self.get_experiment(exp_id)
                record = {
                    "experiment_id": exp_id,
                    "name": exp_data["config"].get("experiment_name", "N/A"),
                    "model_type": exp_data["config"].get("model_type", "N/A"),
                }
                # Flatten metrics
                for k, v in exp_data["metrics"].items():
                    if isinstance(v, (int, float)):
                        record[k] = v
                records.append(record)
            except Exception:
                continue
        return pd.DataFrame(records)
