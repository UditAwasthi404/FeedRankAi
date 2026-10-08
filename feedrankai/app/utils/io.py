import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
import pandas as pd
import yaml


def ensure_dir(path_str: str) -> Path:
    """
    Creates target directories recursively if not already available on filesystem.
    """
    path = Path(path_str)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_versioned_dir(base_path_str: str, prefix: str = "run") -> Path:
    """
    Yields unique timestamped directories preventing concurrent pipeline outputs collision.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = Path(base_path_str) / f"{prefix}_{timestamp}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv(path: str) -> pd.DataFrame:
    """
    Loads raw tabular file frames.
    """
    return pd.read_csv(path)


def write_csv(df: pd.DataFrame, path: str) -> None:
    """
    Saves state metrics to local directories.
    """
    ensure_dir(str(Path(path).parent))
    df.to_csv(path, index=False)


def read_parquet(path: str) -> pd.DataFrame:
    """
    Parses parquet matrices directly from workspaces.
    """
    return pd.read_parquet(path)


def write_parquet(df: pd.DataFrame, path: str) -> None:
    """
    Serializes data frames to parquet formats.
    """
    ensure_dir(str(Path(path).parent))
    df.to_parquet(path, index=False)


def read_json(path: str) -> Dict[str, Any]:
    """
    Returns dynamic dictionaries from file records.
    """
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)
        return data


def write_json(data: Dict[str, Any], path: str) -> None:
    """
    Writes parameters or metadata dictionaries as JSON formats.
    """
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def read_yaml(path: str) -> Dict[str, Any]:
    """
    Parses YAML definitions mapping key configurations.
    """
    with open(path, "r", encoding="utf-8") as f:
        config_data: Dict[str, Any] = yaml.safe_load(f) or {}
        return config_data


def write_yaml(data: Dict[str, Any], path: str) -> None:
    """
    Snapshots configurations.
    """
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, default_flow_style=False)
