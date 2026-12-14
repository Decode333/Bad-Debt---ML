"""Run Phase 5: model evaluation and explainability."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml

from src.models.model_evaluator import ModelEvaluator


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT_DIR / "config"

logger = logging.getLogger(__name__)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")

    return data


def configure_mlflow(config: dict[str, Any]) -> None:
    """Configure MLflow with the existing SQLite tracking database."""
    mlflow_config = config.get("mlflow", {})
    tracking_uri = mlflow_config.get(
        "tracking_uri",
        "sqlite:///mlflow.db",
    )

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

    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = mlflow_config.get(
        "experiment_name",
        "Bad_Debt_Prediction",
    )

    mlflow.set_experiment(experiment_name)

    logger.info(
        "MLflow configured | Experiment=%s | URI=%s",
        experiment_name,
        tracking_uri,
    )


def log_metrics(
    prefix: str,
    metrics: dict[str, Any],
) -> None:
    """Log numeric metrics to MLflow with a prefix."""
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(
                f"{prefix}_{name}",
                float(value),
            )


def run_evaluation() -> None:
    """Execute the Phase 5 evaluation workflow."""
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    logger.info("Starting Phase 5: Model Evaluation.")

    try:
        project_config = load_yaml(
            CONFIG_DIR / "config.yaml"
        )
        model_config = load_yaml(
            CONFIG_DIR / "models.yaml"
        )

        configure_mlflow(project_config)

        evaluator = ModelEvaluator(
            project_root=ROOT_DIR,
            config=model_config,
        )

        with mlflow.start_run(
            run_name="Phase5_Model_Evaluation"
        ):
            mlflow.set_tag("phase", "Phase 5")
            mlflow.set_tag("primary_model", "CatBoost")
            mlflow.set_tag(
                "primary_dataset",
                model_config["phase5"]["primary_dataset"],
            )

            validation_df, outputs = evaluator.run()

            summary = outputs["summary"]
            validation_metrics = summary["validation_metrics"]
            test_metrics = summary["final_test_metrics"]

            mlflow.log_param(
                "primary_dataset",
                summary["primary_dataset"],
            )
            mlflow.log_param(
                "model",
                summary["model"],
            )
            mlflow.log_param(
                "threshold_selection_metric",
                summary["threshold_selection_metric"],
            )
            mlflow.log_param(
                "selected_threshold",
                summary["selected_threshold"],
            )

            log_metrics(
                "validation",
                validation_metrics,
            )
            log_metrics(
                "test",
                test_metrics,
            )

            mlflow.log_artifact(
                str(outputs["validation_report"]),
                artifact_path="reports",
            )
            mlflow.log_artifact(
                str(outputs["final_report"]),
                artifact_path="reports",
            )
            mlflow.log_artifact(
                str(outputs["summary_path"]),
                artifact_path="reports",
            )

            mlflow.log_artifacts(
                str(outputs["final_output_dir"]),
                artifact_path="final_test",
            )

            mlflow.log_artifacts(
                str(outputs["shap_dir"]),
                artifact_path="shap",
            )

            for dataset_version in model_config["phase5"][
                "candidate_datasets"
            ]:
                validation_dir = (
                    ROOT_DIR
                    / "artifacts"
                    / "evaluation"
                    / dataset_version
                    / "validation"
                )

                if validation_dir.exists():
                    mlflow.log_artifacts(
                        str(validation_dir),
                        artifact_path=(
                            f"validation/{dataset_version}"
                        ),
                    )

            logger.info(
                "Phase 5 completed successfully."
            )

            logger.info(
                "Primary dataset: %s",
                summary["primary_dataset"],
            )
            logger.info(
                "Selected threshold: %.2f",
                summary["selected_threshold"],
            )
            logger.info(
                "Final test PR-AUC: %.4f",
                test_metrics["pr_auc"],
            )
            logger.info(
                "Final test ROC-AUC: %.4f",
                test_metrics["roc_auc"],
            )

            print("\nVALIDATION COMPARISON")
            print(
                validation_df[
                    [
                        "dataset_version",
                        "model",
                        "threshold",
                        "precision",
                        "recall",
                        "f1_score",
                        "f2_score",
                        "roc_auc",
                        "pr_auc",
                    ]
                ].to_string(index=False)
            )

            print("\nFINAL TEST METRICS")
            print(
                pd.DataFrame([test_metrics]).to_string(
                    index=False
                )
            )

            print("\nOUTPUT LOCATIONS")
            print(f"Validation report: {outputs['validation_report']}")
            print(f"Final report:      {outputs['final_report']}")
            print(f"Summary:           {outputs['summary_path']}")
            print(f"SHAP outputs:      {outputs['shap_dir']}")

    except Exception:
        logger.exception("Phase 5 model evaluation failed.")
        raise


if __name__ == "__main__":
    run_evaluation()