
import logging
import logging.config
from pathlib import Path

import yaml

from src.utils.paths import ProjectPaths


def setup_logging(
    config_path: Path | None = None,
) -> None:
    """Initialize application logging."""

    ProjectPaths.create_directories()

    logging_path = (
        config_path
        if config_path is not None
        else ProjectPaths.CONFIG_DIR / "logging.yaml"
    )

    if not logging_path.exists():
        raise FileNotFoundError(
            f"Logging configuration not found: {logging_path}"
        )

    with logging_path.open("r", encoding="utf-8") as file:
        logging_config = yaml.safe_load(file)

    # Resolve the configured log file relative to the project root.
    for handler in logging_config.get("handlers", {}).values():
        filename = handler.get("filename")

        if filename:
            handler["filename"] = str(
                ProjectPaths.resolve(filename)
            )

    logging.config.dictConfig(logging_config)
