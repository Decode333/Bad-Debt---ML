
"""Prepare train, validation and test datasets."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml
import pandas as pd

from src.preprocessing import (
    DataPreprocessor,
    PreprocessingError,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_FILE = ROOT_DIR / "config" / "config.yaml"
FEATURE_CONFIG_FILE = ROOT_DIR / "config" / "features.yaml"

FEATURE_DATA_DIR = ROOT_DIR / "data" / "processed" / "features"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "splits"

TARGET_COLUMN = "OUTCOME"

logger = logging.getLogger(__name__)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Invalid YAML configuration: {path}"
        )

    return config


def setup_script_logging() -> None:
    """Configure console logging."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def prepare_dataset(
    dataset_path: Path,
    categorical_columns: list[str],
    training_config: dict[str, Any],
) -> dict[str, Any]:
    """Split, preprocess and save one dataset version."""

    version = dataset_path.stem

    logger.info("=" * 65)
    logger.info("Preparing dataset: %s", version)

    data = pd.read_parquet(dataset_path)

    if TARGET_COLUMN not in data.columns:
        raise PreprocessingError(
            f"{version}: target column '{TARGET_COLUMN}' is missing."
        )

    logger.info(
        "Original dataset shape: %s",
        data.shape,
    )

    preprocessor = DataPreprocessor(
        categorical_columns=categorical_columns,
        target_column=TARGET_COLUMN,
        test_size=float(
            training_config.get("test_size", 0.15)
        ),
        validation_size=float(
            training_config.get("validation_size", 0.15)
        ),
        random_state=int(
            training_config.get("random_state", 42)
        ),
    )

    # Create stratified splits.
    split = preprocessor.split_data(data)

    # Fit only on training data.
    transformed = preprocessor.fit_transform(split)

    # Save matrices and fitted preprocessing pipeline.
    version_output_dir = OUTPUT_DIR / version

    preprocessor.save_outputs(
        split=split,
        transformed=transformed,
        output_directory=version_output_dir,
    )

    # Collect class distribution and shape information.
    summary: dict[str, Any] = {
        "dataset_version": version,
        "original_rows": len(data),
        "original_features": data.shape[1] - 1,
        "training_rows": len(split.y_train),
        "validation_rows": len(split.y_validation),
        "test_rows": len(split.y_test),
        "transformed_features": transformed["X_train"].shape[1],
        "good_train": int((split.y_train == 0).sum()),
        "bad_train": int((split.y_train == 1).sum()),
        "good_validation": int((split.y_validation == 0).sum()),
        "bad_validation": int((split.y_validation == 1).sum()),
        "good_test": int((split.y_test == 0).sum()),
        "bad_test": int((split.y_test == 1).sum()),
    }

    with (
        version_output_dir / "metadata.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    logger.info(
        "%s completed | Train=%d | Validation=%d | Test=%d | "
        "Transformed features=%d",
        version,
        summary["training_rows"],
        summary["validation_rows"],
        summary["test_rows"],
        summary["transformed_features"],
    )

    return summary


def run_preprocessing() -> None:
    """Process all available feature dataset versions."""

    setup_script_logging()

    logger.info("Starting Phase 3: Data Splitting and Preprocessing.")

    config = load_yaml(CONFIG_FILE)
    feature_config = load_yaml(FEATURE_CONFIG_FILE)

    training_config = config.get("training", {})

    categorical_columns = feature_config.get(
        "categorical_columns",
        [],
    )

    if not categorical_columns:
        raise PreprocessingError(
            "No categorical columns configured."
        )

    if not FEATURE_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Feature dataset directory not found: {FEATURE_DATA_DIR}"
        )

    dataset_files = sorted(
        FEATURE_DATA_DIR.glob("*.parquet")
    )

    if not dataset_files:
        raise FileNotFoundError(
            f"No Parquet datasets found in {FEATURE_DATA_DIR}"
        )

    logger.info(
        "Found %d feature datasets.",
        len(dataset_files),
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summaries = []

    for dataset_path in dataset_files:
        summary = prepare_dataset(
            dataset_path=dataset_path,
            categorical_columns=categorical_columns,
            training_config=training_config,
        )

        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)

    summary_path = OUTPUT_DIR / "preprocessing_summary.csv"

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    logger.info(
        "Preprocessing summary saved: %s",
        summary_path,
    )

    logger.info(
        "Phase 3 completed successfully. Processed %d datasets.",
        len(summaries),
    )


if __name__ == "__main__":
    try:
        run_preprocessing()

    except Exception:
        logger.exception(
            "Phase 3 preprocessing failed."
        )
        raise
