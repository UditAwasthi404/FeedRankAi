import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


class JSONFormatter(logging.Formatter):
    """
    Standard structured logging formatter encoding metrics and contexts into flat JSON records.
    """
    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "filename": record.filename,
            "line": record.lineno
        }
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


def setup_logging(log_level_str: str = "INFO", log_dir: str = "./logs") -> None:
    """
    Sets up separate log files for simulation, training, api, and error pipelines.
    Console logs are mirrored with standard text output for local developer visibility.
    """
    # Normalize path and make directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    numeric_level = getattr(logging, log_level_str.upper(), logging.INFO)

    # Root config
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()

    # Console Handler (Human-readable text)
    console_formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s] (%(filename)s:%(lineno)d) %(message)s"
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_formatter)
    console_handler.setLevel(numeric_level)
    root_logger.addHandler(console_handler)

    # Custom log files mapping
    log_files = {
        "simulation": "simulation.log",
        "training": "training.log",
        "api": "api.log",
        "errors": "errors.log"
    }

    json_formatter = JSONFormatter()

    for logger_name, file_name in log_files.items():
        logger = logging.getLogger(logger_name)
        logger.setLevel(numeric_level)
        logger.propagate = True  # Allows root handlers to capture outputs too

        file_handler = logging.FileHandler(log_path / file_name, encoding="utf-8")
        file_handler.setFormatter(json_formatter)
        
        # Enforce error logs to catch only WARNING and above
        if logger_name == "errors":
            file_handler.setLevel(logging.WARNING)
        else:
            file_handler.setLevel(numeric_level)

        logger.addHandler(file_handler)
