import os
from pathlib import Path
from typing import Any, Dict
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class Settings(BaseSettings):
    """
    Pydantic-Settings definition mapping environment configurations.
    All properties load directly from the environment or default templates.
    """
    app_env: str = "development"
    log_level: str = "info"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Directory Layout Parameters (relies on root directory structure)
    data_dir: str = "./data"
    experiments_dir: str = "./experiments"
    models_dir: str = "./data/models"
    configs_dir: str = "./configs"
    logs_dir: str = "./logs"

    # Settings loading specification
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def load_yaml_config(self, filename: str) -> Dict[str, Any]:
        """
        Robust loader returning mapped dictionary values from targeted YAML profiles.
        Enforces strict compliance with the zero-hardcoded-values architectural policy.
        """
        configs_path = Path(self.configs_dir) / filename
        if not configs_path.exists():
            raise FileNotFoundError(
                f"Configuration mapping '{filename}' not found under '{self.configs_dir}'."
            )
        
        with open(configs_path, "r", encoding="utf-8") as f:
            config_data: Dict[str, Any] = yaml.safe_load(f) or {}
            return config_data
