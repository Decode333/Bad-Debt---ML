
from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import ProjectPaths


class ConfigurationError(Exception):
    """Raised when project configuration is invalid."""


class Config:
    """Load and provide access to project configuration."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.config_path = (
            Path(config_path)
            if config_path
            else ProjectPaths.CONFIG_DIR / "config.yaml"
        )

        self._config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            raise ConfigurationError(
                f"Configuration file not found: {self.config_path}"
            )

        try:
            with self.config_path.open("r", encoding="utf-8") as file:
                config = yaml.safe_load(file)

        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Invalid YAML configuration: {exc}"
            ) from exc

        if not isinstance(config, dict):
            raise ConfigurationError(
                "Configuration must contain a YAML mapping."
            )

        return config

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a nested configuration value using dot notation."""

        value = self._config

        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default

            value = value[part]

        return value

    @property
    def data(self) -> dict[str, Any]:
        """Return the complete configuration."""

        return self._config
