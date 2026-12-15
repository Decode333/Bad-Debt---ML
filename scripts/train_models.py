
"""Train and compare models across all dataset versions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml

from src.models import ModelTrainer, ModelTrainingError


ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_FILE = ROOT_DIR / "config" / "config.yaml"
MODEL_CONFIG_FILE = ROOT_DIR / "config" / "models.yaml"

SPLIT_DIRECTORY = ROOT_DIR / "data" / "processed" / "splits"
MODEL_DIRECTORY = ROOT_DIR / "models"

REPORT_DIRECTORY = ROOT_DIR / "artifacts" / "reports"

logger = logging.getLogger(__name__)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load and validate YAML configuration."""

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Invalid configuration file: {path}"
        )

    return config


def setup_logging() -> None:
    """Configure application logging."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )



def setup_mlflow(config: dict[str, Any]) -> None:
    """Configure MLflow with a SQLite tracking backend."""

    mlflow_config = config.get("mlflow", {})

    tracking_uri = mlflow_config.get(
        "tracking_uri",
        "sqlite:///mlflow.db",
    )

    # Resolve SQLite database path relative to project root.
    if tracking_uri.startswith("sqlite:///"):

        database_location = tracking_uri.removeprefix(
            "sqlite:///"
        )

        database_path = Path(database_location)

        if not database_path.is_absolute():
            database_path = ROOT_DIR / database_path

        database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        tracking_uri = (
            f"sqlite:///{database_path.resolve().as_posix()}"
        )

    else:
        # Support local filesystem or remote tracking URIs.
        if not tracking_uri.startswith(("http://", "https://")):
            tracking_path = Path(tracking_uri)

            if not tracking_path.is_absolute():
                tracking_path = ROOT_DIR / tracking_path

            tracking_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            tracking_uri = str(tracking_path.resolve())

    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = mlflow_config.get(
        "experiment_name",
        "Bad_Debt_Prediction",
    )

    mlflow.set_experiment(experiment_name)

    logger.info(
        "MLflow configured | Experiment=%s | Tracking URI=%s",
        experiment_name,
        tracking_uri,
    )



def run_training() -> None:
    """Execute model training across all six datasets."""

    setup_logging()

    logger.info("Starting Phase 4: Model Training.")

    config = load_yaml(CONFIG_FILE)
    model_config = load_yaml(MODEL_CONFIG_FILE)

    setup_mlflow(config)

    training_config = config.get("training", {})

    random_state = int(
        training_config.get("random_state", 42)
    )

    if not SPLIT_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Split directory not found: {SPLIT_DIRECTORY}"
        )

    dataset_directories = sorted(
        path
        for path in SPLIT_DIRECTORY.iterdir()
        if path.is_dir()
    )

    if not dataset_directories:
        raise FileNotFoundError(
            "No prepared dataset directories found."
        )

    logger.info(
        "Found %d dataset versions.",
        len(dataset_directories),
    )

    trainer = ModelTrainer(
        split_directory=SPLIT_DIRECTORY,
        model_directory=MODEL_DIRECTORY,
        model_config=model_config,
        random_state=random_state,
    )

    all_results = []

    for dataset_directory in dataset_directories:

        dataset_version = dataset_directory.name

        try:
            logger.info(
                "Starting model comparison for %s.",
                dataset_version,
            )

            results = trainer.train_dataset(
                dataset_version
            )

            all_results.extend(results)

        except Exception:
            logger.exception(
                "Dataset training failed: %s",
                dataset_version,
            )

    if not all_results:
        raise ModelTrainingError(
            "No models were successfully trained."
        )

    results_df = pd.DataFrame(all_results)

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save all candidate model results.
    comparison_path = (
        REPORT_DIRECTORY / "model_comparison.csv"
    )

    results_df.sort_values(
        ["Dataset_Version", "PR_AUC"],
        ascending=[True, False],
    ).to_csv(
        comparison_path,
        index=False,
    )

    # Select the highest PR-AUC model per dataset.
    best_models = trainer.save_best_models(
        results_df
    )

    best_models_path = (
        REPORT_DIRECTORY / "best_models_summary.csv"
    )

    best_models.to_csv(
        best_models_path,
        index=False,
    )

    logger.info(
        "Model comparison saved: %s",
        comparison_path,
    )

    logger.info(
        "Best model summary saved: %s",
        best_models_path,
    )

    logger.info(
        "Phase 4 completed | Successful model runs=%d | "
        "Datasets with selected models=%d",
        len(results_df),
        len(best_models),
    )

    print("\nMODEL COMPARISON")
    print(
        results_df[
            [
                "Dataset_Version",
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score",
                "ROC_AUC",
                "PR_AUC",
            ]
        ].sort_values(
            ["Dataset_Version", "PR_AUC"],
            ascending=[True, False],
        ).to_string(index=False)
    )

    print("\nBEST MODEL FOR EACH DATASET")
    print(
        best_models[
            [
                "Dataset_Version",
                "Model",
                "PR_AUC",
                "ROC_AUC",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    try:
        run_training()

    except Exception:
        logging.getLogger(__name__).exception(
            "Phase 4 model training failed."
        )
        raise
