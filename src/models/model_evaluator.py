"""Phase 5 model evaluation and explainability."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


class ModelEvaluationError(Exception):
    """Raised when model evaluation cannot be completed."""


class ModelEvaluator:
    """Evaluate saved models and generate explainability artifacts."""

    def __init__(
        self,
        project_root: Path,
        config: dict[str, Any],
    ) -> None:
        self.project_root = project_root
        self.config = config
        self.phase_config = config.get("phase5", {})

        self.models_dir = project_root / "models"
        self.splits_dir = project_root / "data" / "processed" / "splits"
        self.reports_dir = project_root / "artifacts" / "reports"
        self.plots_dir = project_root / "artifacts" / "plots"

        self.evaluation_dir = project_root / "artifacts" / "evaluation"
        self.evaluation_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        threshold_config = self.phase_config.get("threshold", {})
        self.threshold_min = float(threshold_config.get("minimum", 0.01))
        self.threshold_max = float(threshold_config.get("maximum", 0.99))
        self.threshold_step = float(threshold_config.get("step", 0.01))

        shap_config = self.phase_config.get("shap", {})
        self.shap_sample_size = int(shap_config.get("sample_size", 1000))
        self.random_state = int(
            self.phase_config.get("random_state", 42)
        )

        if not 0 < self.threshold_min < self.threshold_max < 1:
            raise ValueError("Invalid threshold range.")

        if self.threshold_step <= 0:
            raise ValueError("Threshold step must be positive.")

    @staticmethod
    def _load_target(path: Path) -> np.ndarray:
        """Load a target Parquet file as a one-dimensional array."""
        if not path.exists():
            raise FileNotFoundError(f"Target file not found: {path}")

        target = pd.read_parquet(path)

        if isinstance(target, pd.DataFrame):
            if target.shape[1] != 1:
                raise ModelEvaluationError(
                    f"Expected one target column in {path}; "
                    f"found {target.shape[1]}."
                )
            target = target.iloc[:, 0]

        values = target.to_numpy().ravel()

        if not np.isin(values, [0, 1]).all():
            raise ModelEvaluationError(
                f"Target contains values other than 0 and 1: {path}"
            )

        return values.astype(np.int8)

    def _load_dataset(
        self,
        dataset_version: str,
        split: str,
    ) -> tuple[Any, np.ndarray]:
        """Load a transformed feature matrix and its target."""
        split_dir = self.splits_dir / dataset_version

        x_path = split_dir / f"X_{split}.npz"
        y_path = split_dir / f"y_{split}.parquet"

        if not x_path.exists():
            raise FileNotFoundError(f"Feature matrix not found: {x_path}")

        X = load_npz(x_path)
        y = self._load_target(y_path)

        if X.shape[0] != len(y):
            raise ModelEvaluationError(
                f"Feature/target row mismatch for {dataset_version} "
                f"({split}): X={X.shape[0]}, y={len(y)}"
            )

        return X, y

    def _load_model(self, dataset_version: str) -> Any:
        """Load the saved best model for a dataset version."""
        model_path = (
            self.models_dir / dataset_version / "best_model.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(f"Best model not found: {model_path}")

        return joblib.load(model_path)

    def _optimise_threshold(
        self,
        y_true: np.ndarray,
        probabilities: np.ndarray,
    ) -> tuple[float, pd.DataFrame]:
        """Select the threshold with the highest validation F2-score."""
        thresholds = np.arange(
            self.threshold_min,
            self.threshold_max + self.threshold_step / 2,
            self.threshold_step,
        )

        results: list[dict[str, float]] = []

        for threshold in thresholds:
            predictions = (probabilities >= threshold).astype(np.int8)

            precision = precision_score(
                y_true, predictions, zero_division=0
            )
            recall = recall_score(
                y_true, predictions, zero_division=0
            )
            f1 = f1_score(y_true, predictions, zero_division=0)
            f2 = fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0,
            )

            results.append(
                {
                    "Threshold": float(threshold),
                    "Precision": float(precision),
                    "Recall": float(recall),
                    "F1_Score": float(f1),
                    "F2_Score": float(f2),
                }
            )

        threshold_df = pd.DataFrame(results)

        # In a tie, prefer higher precision.
        best_row = threshold_df.sort_values(
            ["F2_Score", "Precision"],
            ascending=[False, False],
        ).iloc[0]

        return float(best_row["Threshold"]), threshold_df

    @staticmethod
    def _calculate_metrics(
        y_true: np.ndarray,
        probabilities: np.ndarray,
        threshold: float,
    ) -> dict[str, float]:
        """Calculate classification and ranking metrics."""
        predictions = (probabilities >= threshold).astype(np.int8)

        return {
            "threshold": float(threshold),
            "accuracy": float(
                accuracy_score(y_true, predictions)
            ),
            "precision": float(
                precision_score(
                    y_true, predictions, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_true, predictions, zero_division=0
                )
            ),
            "f1_score": float(
                f1_score(y_true, predictions, zero_division=0)
            ),
            "f2_score": float(
                fbeta_score(
                    y_true, predictions, beta=2, zero_division=0
                )
            ),
            "roc_auc": float(
                roc_auc_score(y_true, probabilities)
            ),
            "pr_auc": float(
                average_precision_score(y_true, probabilities)
            ),
        }

    def _save_confusion_matrix(
        self,
        y_true: np.ndarray,
        probabilities: np.ndarray,
        threshold: float,
        output_path: Path,
        title: str,
    ) -> None:
        """Save a confusion matrix plot."""
        predictions = (probabilities >= threshold).astype(np.int8)
        matrix = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        )

        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(matrix, cmap="Blues")

        ax.set_title(title)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_xticks([0, 1], labels=["Good", "Bad"])
        ax.set_yticks([0, 1], labels=["Good", "Bad"])

        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:,}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=12,
                )

        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def _save_roc_curve(
        y_true: np.ndarray,
        probabilities: np.ndarray,
        output_path: Path,
        title: str,
    ) -> None:
        """Save ROC curve."""
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        auc_value = roc_auc_score(y_true, probabilities)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(
            fpr,
            tpr,
            label=f"ROC-AUC = {auc_value:.4f}",
        )
        ax.plot([0, 1], [0, 1], linestyle="--", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def _save_precision_recall_curve(
        y_true: np.ndarray,
        probabilities: np.ndarray,
        output_path: Path,
        title: str,
    ) -> None:
        """Save Precision-Recall curve."""
        precision, recall, _ = precision_recall_curve(
            y_true, probabilities
        )
        ap = average_precision_score(y_true, probabilities)
        baseline = float(np.mean(y_true))

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(
            recall,
            precision,
            label=f"PR-AUC = {ap:.4f}",
        )
        ax.axhline(
            baseline,
            linestyle="--",
            label=f"Positive prevalence = {baseline:.4f}",
        )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    def _load_feature_names(
        self,
        dataset_version: str,
        feature_count: int,
    ) -> list[str]:
        """Load transformed feature names or create safe fallbacks."""
        path = (
            self.splits_dir
            / dataset_version
            / "transformed_feature_names.csv"
        )

        if path.exists():
            feature_df = pd.read_csv(path)

            if feature_df.empty:
                names = []
            else:
                names = (
                    feature_df.iloc[:, 0]
                    .astype(str)
                    .tolist()
                )

            if len(names) == feature_count:
                return names

            logger.warning(
                "Feature-name count mismatch for %s: "
                "names=%d, features=%d. Using generated names.",
                dataset_version,
                len(names),
                feature_count,
            )

        return [
            f"feature_{index}"
            for index in range(feature_count)
        ]

    def _generate_shap(
        self,
        dataset_version: str,
        model: Any,
        X: Any,
    ) -> Path:
        """Generate SHAP summary and global feature importance plots."""
        output_dir = (
            self.evaluation_dir
            / dataset_version
            / "shap"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        sample_size = min(self.shap_sample_size, X.shape[0])

        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(
            X.shape[0],
            size=sample_size,
            replace=False,
        )

        # SHAP receives a manageable dense sample only.
        # This does not modify or impute the underlying data.
        X_sample = X[indices].toarray()

        feature_names = self._load_feature_names(
            dataset_version,
            X.shape[1],
        )

        logger.info(
            "Generating SHAP values for %s using %d rows and %d features.",
            dataset_version,
            sample_size,
            X.shape[1],
        )

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # Support both list-based and ndarray SHAP return formats.
        if isinstance(shap_values, list):
            shap_values = (
                shap_values[1]
                if len(shap_values) > 1
                else shap_values[0]
            )

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]

        if shap_values.ndim != 2:
            raise ModelEvaluationError(
                f"Unexpected SHAP output shape: {shap_values.shape}"
            )

        # CatBoost SHAP outputs can include an additional bias column.
        if shap_values.shape[1] == len(feature_names) + 1:
            shap_values = shap_values[:, :-1]

        if shap_values.shape[1] != len(feature_names):
            raise ModelEvaluationError(
                "SHAP feature count does not match feature names: "
                f"{shap_values.shape[1]} vs {len(feature_names)}"
            )

        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=feature_names,
            show=False,
            max_display=20,
        )
        plt.gcf().set_size_inches(11, 8)
        plt.tight_layout()
        plt.savefig(
            output_dir / "shap_summary.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=feature_names,
            plot_type="bar",
            show=False,
            max_display=20,
        )
        plt.gcf().set_size_inches(11, 8)
        plt.tight_layout()
        plt.savefig(
            output_dir / "shap_feature_importance.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        importance = np.abs(shap_values).mean(axis=0)

        importance_df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Mean_Absolute_SHAP": importance,
            }
        ).sort_values(
            "Mean_Absolute_SHAP",
            ascending=False,
        )

        importance_df.to_csv(
            output_dir / "shap_feature_importance.csv",
            index=False,
        )

        return output_dir

    def _evaluate_validation(
        self,
        dataset_version: str,
    ) -> dict[str, Any]:
        """Evaluate a candidate using validation data only."""
        logger.info(
            "Evaluating validation data for %s.",
            dataset_version,
        )

        model = self._load_model(dataset_version)
        X_validation, y_validation = self._load_dataset(
            dataset_version,
            "validation",
        )

        probabilities = model.predict_proba(X_validation)[:, 1]

        threshold, threshold_df = self._optimise_threshold(
            y_validation,
            probabilities,
        )

        metrics = self._calculate_metrics(
            y_validation,
            probabilities,
            threshold,
        )

        output_dir = (
            self.evaluation_dir / dataset_version / "validation"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        threshold_df.to_csv(
            output_dir / "threshold_comparison.csv",
            index=False,
        )

        pd.DataFrame(
            {
                "actual": y_validation,
                "probability_bad": probabilities,
                "predicted_bad": (
                    probabilities >= threshold
                ).astype(np.int8),
            }
        ).to_csv(
            output_dir / "validation_predictions.csv",
            index=False,
        )

        self._save_confusion_matrix(
            y_validation,
            probabilities,
            threshold,
            output_dir / "confusion_matrix.png",
            f"{dataset_version} - Validation",
        )

        self._save_roc_curve(
            y_validation,
            probabilities,
            output_dir / "roc_curve.png",
            f"{dataset_version} - Validation ROC",
        )

        self._save_precision_recall_curve(
            y_validation,
            probabilities,
            output_dir / "precision_recall_curve.png",
            f"{dataset_version} - Validation PR",
        )

        result = {
            "dataset_version": dataset_version,
            "model": "CatBoost",
            **metrics,
        }

        with (output_dir / "metrics.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(result, file, indent=4)

        logger.info(
            "%s validation | Threshold=%.2f | "
            "PR-AUC=%.4f | ROC-AUC=%.4f | "
            "Precision=%.4f | Recall=%.4f | F2=%.4f",
            dataset_version,
            threshold,
            metrics["pr_auc"],
            metrics["roc_auc"],
            metrics["precision"],
            metrics["recall"],
            metrics["f2_score"],
        )

        return {
            "result": result,
            "threshold": threshold,
            "model": model,
            "threshold_table": threshold_df,
            "output_dir": output_dir,
        }

    def _evaluate_final_test(
        self,
        dataset_version: str,
        model: Any,
        threshold: float,
    ) -> dict[str, Any]:
        """Evaluate the primary model on the untouched test set."""
        logger.info(
            "Starting final test evaluation for %s.",
            dataset_version,
        )

        X_test, y_test = self._load_dataset(
            dataset_version,
            "test",
        )

        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = self._calculate_metrics(
            y_test,
            probabilities,
            threshold,
        )

        output_dir = (
            self.evaluation_dir / dataset_version / "test"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        predictions = (
            probabilities >= threshold
        ).astype(np.int8)

        pd.DataFrame(
            {
                "actual": y_test,
                "probability_bad": probabilities,
                "predicted_bad": predictions,
            }
        ).to_csv(
            output_dir / "test_predictions.csv",
            index=False,
        )

        self._save_confusion_matrix(
            y_test,
            probabilities,
            threshold,
            output_dir / "confusion_matrix.png",
            f"{dataset_version} - Final Test",
        )

        self._save_roc_curve(
            y_test,
            probabilities,
            output_dir / "roc_curve.png",
            f"{dataset_version} - Final Test ROC",
        )

        self._save_precision_recall_curve(
            y_test,
            probabilities,
            output_dir / "precision_recall_curve.png",
            f"{dataset_version} - Final Test PR",
        )

        result = {
            "dataset_version": dataset_version,
            "model": "CatBoost",
            "evaluation_set": "test",
            **metrics,
        }

        with (output_dir / "metrics.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(result, file, indent=4)

        logger.info(
            "FINAL TEST | %s | Threshold=%.2f | "
            "PR-AUC=%.4f | ROC-AUC=%.4f | "
            "Precision=%.4f | Recall=%.4f | F2=%.4f",
            dataset_version,
            threshold,
            metrics["pr_auc"],
            metrics["roc_auc"],
            metrics["precision"],
            metrics["recall"],
            metrics["f2_score"],
        )

        # SHAP is generated after the primary model has been fixed.
        shap_dir = self._generate_shap(
            dataset_version,
            model,
            X_test,
        )

        return {
            "result": result,
            "output_dir": output_dir,
            "shap_dir": shap_dir,
        }

    def run(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Run validation comparison and final primary-model evaluation."""
        candidates = self.phase_config.get(
            "candidate_datasets",
            ["V1_All_Features", "V6_Combined"],
        )
        primary_dataset = self.phase_config.get(
            "primary_dataset",
            "V6_Combined",
        )

        if primary_dataset not in candidates:
            raise ModelEvaluationError(
                "Primary dataset must be included in candidate_datasets."
            )

        validation_results: list[dict[str, Any]] = []
        evaluated: dict[str, dict[str, Any]] = {}

        for dataset_version in candidates:
            try:
                evaluation = self._evaluate_validation(
                    dataset_version
                )
                evaluated[dataset_version] = evaluation
                validation_results.append(evaluation["result"])

            except Exception:
                logger.exception(
                    "Validation evaluation failed for %s.",
                    dataset_version,
                )
                raise

        validation_df = pd.DataFrame(validation_results)
        validation_report = (
            self.reports_dir / "phase5_validation_comparison.csv"
        )
        validation_df.to_csv(
            validation_report,
            index=False,
        )

        # V6 is preselected. The test set is not used to select a model.
        primary = evaluated[primary_dataset]
        selected_threshold = primary["threshold"]
        selected_model = primary["model"]

        final_evaluation = self._evaluate_final_test(
            primary_dataset,
            selected_model,
            selected_threshold,
        )

        final_result = final_evaluation["result"]

        final_report_path = (
            self.reports_dir / "phase5_final_test_metrics.csv"
        )
        pd.DataFrame([final_result]).to_csv(
            final_report_path,
            index=False,
        )

        summary = {
            "primary_dataset": primary_dataset,
            "model": "CatBoost",
            "threshold_selection_metric": "F2",
            "selected_threshold": selected_threshold,
            "validation_metrics": primary["result"],
            "final_test_metrics": final_result,
        }

        summary_path = (
            self.reports_dir / "phase5_final_summary.json"
        )
        with summary_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=4)

        return validation_df, {
            "summary": summary,
            "validation_report": validation_report,
            "final_report": final_report_path,
            "summary_path": summary_path,
            "final_output_dir": final_evaluation["output_dir"],
            "shap_dir": final_evaluation["shap_dir"],
        }