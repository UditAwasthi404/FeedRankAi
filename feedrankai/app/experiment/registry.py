from pathlib import Path
from typing import Any, Dict, List, Optional
from feedrankai.app.config.constants import ModelType
from feedrankai.app.utils.io import (
    ensure_dir,
    read_json,
    read_yaml,
    write_json,
    write_yaml,
)


class ModelRegistry:
    """
    Manages versioned models storage under 'data/models/{model_type}/v{version}/'.
    Provides interfaces to save, load, identify, and list model parameters.
    """
    def __init__(self, models_dir: str = "./data/models") -> None:
        self.models_dir = Path(models_dir)
        ensure_dir(str(self.models_dir))

    def _get_next_version(self, model_type: ModelType) -> str:
        """
        Auto-increments version layouts under 'data/models/{model_type}/'.
        """
        model_path = self.models_dir / model_type.value
        if not model_path.exists():
            return "v1"

        versions = []
        for v_dir in model_path.glob("v*"):
            if v_dir.is_dir():
                v_str = v_dir.name[1:]  # strip 'v'
                try:
                    versions.append(int(v_str))
                except ValueError:
                    continue

        next_val = max(versions) + 1 if versions else 1
        return f"v{next_val}"

    def save_model(
        self,
        model_type: ModelType,
        model: Any,
        metrics: Dict[str, Any],
        config: Dict[str, Any]
    ) -> str:
        """
        Saves model and metadata components into a versioned folder:
        data/models/{model_type}/{version}/
        ├── model.pkl
        ├── metrics.json
        └── config.yaml
        """
        version = self._get_next_version(model_type)
        version_dir = self.models_dir / model_type.value / version
        ensure_dir(str(version_dir))

        # Call the model's own save method, passing the path prefix.
        # Each ranker (RF, XGB, LGBM, Neural) serialises itself with its native format.
        model_path_prefix = str(version_dir / "model")
        if hasattr(model, "save"):
            model.save(model_path_prefix)
        else:
            # Fallback: best-effort pickle for unknown objects (e.g. during testing)
            import pickle
            with open(model_path_prefix + ".pkl", "wb") as f:
                pickle.dump(model, f)

        # Snapshot configurations and metadata parameters
        write_yaml(config, str(version_dir / "config.yaml"))
        write_json(metrics, str(version_dir / "metrics.json"))

        return version

    def latest_version(self, model_type: ModelType) -> str:
        """
        Retrieves the latest version tag string.
        """
        model_path = self.models_dir / model_type.value
        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist for '{model_type.value}'.")

        versions = []
        for v_dir in model_path.glob("v*"):
            if v_dir.is_dir():
                try:
                    versions.append(int(v_dir.name[1:]))
                except ValueError:
                    continue

        if not versions:
            raise FileNotFoundError(f"No versions registered for model type '{model_type.value}'.")

        return f"v{max(versions)}"

    def load_model(self, model_type: ModelType, version: Optional[str] = None) -> str:
        """
        Returns the model path prefix for the given version.
        Callers must instantiate the correct Ranker and call ranker.load(path) themselves.
        """
        target_version = version or self.latest_version(model_type)
        version_dir = self.models_dir / model_type.value / target_version

        if not version_dir.exists():
            raise FileNotFoundError(
                f"Model directory not found for type '{model_type.value}' version '{target_version}'."
            )

        return str(version_dir / "model")

    def list_versions(self, model_type: ModelType) -> List[str]:
        """
        Returns all registered versions.
        """
        model_path = self.models_dir / model_type.value
        if not model_path.exists():
            return []

        versions = []
        for v_dir in model_path.glob("v*"):
            if v_dir.is_dir():
                versions.append(v_dir.name)
        return sorted(versions)

    def get_model_metadata(self, model_type: ModelType, version: str) -> Dict[str, Any]:
        """
        Gathers metric results and settings configs of versioned models.
        """
        version_dir = self.models_dir / model_type.value / version
        if not version_dir.exists():
            raise FileNotFoundError(
                f"Version folder '{version}' for type '{model_type.value}' does not exist."
            )

        config_data = {}
        metrics_data = {}

        config_file = version_dir / "config.yaml"
        if config_file.exists():
            config_data = read_yaml(str(config_file))

        metrics_file = version_dir / "metrics.json"
        if metrics_file.exists():
            metrics_data = read_json(str(metrics_file))

        return {
            "model_type": model_type.value,
            "version": version,
            "model_path": str(version_dir / "model"),
            "config": config_data,
            "metrics": metrics_data
        }

    def compare_models(self, model_types: List[ModelType]) -> Dict[str, Any]:
        """
        Aggregates benchmark logs comparing latest instances of models.
        """
        comparison: Dict[str, Any] = {}
        for m_type in model_types:
            try:
                version = self.latest_version(m_type)
                metadata = self.get_model_metadata(m_type, version)
                comparison[m_type.value] = metadata
            except Exception:
                continue
        return comparison
