
"""Model training and validation for bad-debt prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


logger = logging.getLogger(__name__)


class ModelTrainingError(Exception):
    """Raised when model training or evaluation fails."""


class ModelTrainer:
    """Train and compare multiple models for each dataset version."""

    def __init__(
        self,
        split_directory: Path,
        model_directory: Path,
        model_config: dict[str, Any],
        random_state: int = 42,
    ) -> None:

        self.split_directory = split_directory
        self.model_directory = model_directory
        self.model_config = model_config
        self.random_state = random_state

        self.training_config = model_config.get("training", {})
        self.model_parameters = model_config.get("models", {})

        self.default_threshold = float(
            self.training_config.get("default_threshold", 0.5)
        )

        self.max_dense_cells = int(
            self.training_config.get("max_dense_cells", 25_000_000)
        )

        self.metric_name = self.training_config.get(
            "primary_metric", "PR_AUC"
        )

        if self.metric_name != "PR_AUC":
            raise ValueError(
                "This training workflow currently selects models "
                "using PR_AUC."
            )

    @staticmethod
    def _load_split(
        directory: Path,
        split_name: str,
    ) -> tuple[Any, np.ndarray]:
        """Load one feature matrix and its target vector."""

        X_path = directory / f"X_{split_name}.npz"
        y_path = directory / f"y_{split_name}.parquet"

        if not X_path.exists() or not y_path.exists():
            raise ModelTrainingError(
                f"Missing split files for {split_name}: {directory}"
            )

        X = load_npz(X_path).tocsr()

        y = pd.read_parquet(y_path)["OUTCOME"].to_numpy()

        if X.shape[0] != len(y):
            raise ModelTrainingError(
                f"Feature/target row mismatch for {split_name}."
            )

        if set(np.unique(y)) != {0, 1}:
            raise ModelTrainingError(
                f"Unexpected target values in {split_name}."
            )

        return X, y

    def _load_dataset(
        self,
        dataset_version: str,
    ) -> dict[str, Any]:
        """Load training and validation data."""

        directory = self.split_directory / dataset_version

        if not directory.exists():
            raise FileNotFoundError(
                f"Split directory not found: {directory}"
            )

        X_train, y_train = self._load_split(directory, "train")
        X_validation, y_validation = self._load_split(
            directory, "validation"
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_validation": X_validation,
            "y_validation": y_validation,
        }

    @staticmethod
    def _contains_nan(matrix: Any) -> bool:
        """Check whether a sparse or dense matrix contains NaN."""

        if hasattr(matrix, "data"):
            return bool(np.isnan(matrix.data).any())

        return bool(np.isnan(matrix).any())

    def _create_models(
        self,
        y_train: np.ndarray,
    ) -> dict[str, Any]:
        """Create enabled model instances."""

        positive_count = int(np.sum(y_train == 1))
        negative_count = int(np.sum(y_train == 0))

        scale_pos_weight = negative_count / max(positive_count, 1)

        candidates = {
            "LogisticRegression": lambda p: LogisticRegression(
                max_iter=int(p.get("max_iter", 2000)),
                solver=str(p.get("solver", "saga")),
                class_weight=p.get("class_weight", "balanced"),
                random_state=self.random_state,
            ),

            "RandomForest": lambda p: RandomForestClassifier(
                n_estimators=int(p.get("n_estimators", 300)),
                max_depth=p.get("max_depth", 15),
                min_samples_split=int(p.get("min_samples_split", 5)),
                min_samples_leaf=int(p.get("min_samples_leaf", 2)),
                class_weight=p.get("class_weight", "balanced_subsample"),
                n_jobs=int(p.get("n_jobs", -1)),
                random_state=self.random_state,
            ),

            "XGBoost": lambda p: XGBClassifier(
                n_estimators=int(p.get("n_estimators", 400)),
                max_depth=int(p.get("max_depth", 5)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                subsample=float(p.get("subsample", 0.8)),
                colsample_bytree=float(p.get("colsample_bytree", 0.8)),
                reg_lambda=float(p.get("reg_lambda", 1.0)),
                scale_pos_weight=scale_pos_weight,
                n_jobs=int(p.get("n_jobs", -1)),
                tree_method=p.get("tree_method", "hist"),
                eval_metric="logloss",
                random_state=self.random_state,
            ),

            "LightGBM": lambda p: LGBMClassifier(
                n_estimators=int(p.get("n_estimators", 400)),
                max_depth=int(p.get("max_depth", -1)),
                num_leaves=int(p.get("num_leaves", 31)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                subsample=float(p.get("subsample", 0.8)),
                colsample_bytree=float(p.get("colsample_bytree", 0.8)),
                reg_lambda=float(p.get("reg_lambda", 1.0)),
                scale_pos_weight=scale_pos_weight,
                verbosity=int(p.get("verbosity", -1)),
                n_jobs=int(p.get("n_jobs", -1)),
                random_state=self.random_state,
            ),

            "CatBoost": lambda p: CatBoostClassifier(
                iterations=int(p.get("iterations", 400)),
                depth=int(p.get("depth", 6)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                l2_leaf_reg=float(p.get("l2_leaf_reg", 3.0)),
                auto_class_weights=p.get(
                    "auto_class_weights", "Balanced"
                ),
                verbose=p.get("verbose", False),
                allow_writing_files=p.get(
                    "allow_writing_files", False
                ),
                thread_count=int(p.get("thread_count", -1)),
                random_seed=self.random_state,
            ),

            "HistGradientBoosting": lambda p: HistGradientBoostingClassifier(
                max_iter=int(p.get("max_iter", 200)),
                learning_rate=float(p.get("learning_rate", 0.08)),
                max_leaf_nodes=int(p.get("max_leaf_nodes", 31)),
                l2_regularization=float(
                    p.get("l2_regularization", 1.0)
                ),
                class_weight=p.get("class_weight", "balanced"),
                random_state=self.random_state,
            ),
        }

        models = {}

        for name, factory in candidates.items():
            key = name.lower()

            config = self.model_parameters.get(key, {})

            if not config.get("enabled", True):
                logger.info("%s disabled in configuration.", name)
                continue

            models[name] = factory(config)

        return models

    def _evaluate(
        self,
        model: Any,
        X_validation: Any,
        y_validation: np.ndarray,
    ) -> dict[str, float]:
        """Calculate validation metrics at the configured threshold."""

        probabilities = model.predict_proba(X_validation)

        classes = list(model.classes_)

        if 1 not in classes:
            raise ModelTrainingError(
                "Trained model does not contain the positive class."
            )

        positive_index = classes.index(1)
        y_probability = probabilities[:, positive_index]

        y_prediction = (
            y_probability >= self.default_threshold
        ).astype(np.int8)

        return {
            "Accuracy": float(
                accuracy_score(y_validation, y_prediction)
            ),
            "Precision": float(
                precision_score(
                    y_validation, y_prediction, zero_division=0
                )
            ),
            "Recall": float(
                recall_score(
                    y_validation, y_prediction, zero_division=0
                )
            ),
            "F1_Score": float(
                f1_score(
                    y_validation, y_prediction, zero_division=0
                )
            ),
            "ROC_AUC": float(
                roc_auc_score(y_validation, y_probability)
            ),
            "PR_AUC": float(
                average_precision_score(
                    y_validation, y_probability
                )
            ),
        }

    def _train_candidate(
        self,
        dataset_version: str,
        model_name: str,
        model: Any,
        dataset: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Train and validate one model candidate."""

        X_train = dataset["X_train"]
        y_train = dataset["y_train"]

        X_validation = dataset["X_validation"]
        y_validation = dataset["y_validation"]

        has_nan = self._contains_nan(X_train)

        # Logistic Regression does not support NaN values.
        if model_name == "LogisticRegression" and has_nan:
            logger.warning(
                "%s skipped for %s: numerical NaN values are present.",
                model_name,
                dataset_version,
            )
            return None

        # HistGradientBoosting requires dense matrices.
        if model_name == "HistGradientBoosting":

            total_cells = (
                X_train.shape[0] * X_train.shape[1]
                + X_validation.shape[0] * X_validation.shape[1]
            )

            if total_cells > self.max_dense_cells:
                logger.warning(
                    "%s skipped for %s: dense matrix size %d "
                    "exceeds configured limit %d.",
                    model_name,
                    dataset_version,
                    total_cells,
                    self.max_dense_cells,
                )
                return None

            X_train = X_train.toarray()

        model_path = (
            self.model_directory
            / dataset_version
            / "candidates"
            / f"{model_name}.joblib"
        )

        model_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "Training %s on %s.",
            model_name,
            dataset_version,
        )

        with mlflow.start_run(
            run_name=f"{dataset_version}_{model_name}"
        ):

            mlflow.log_params({
                "dataset_version": dataset_version,
                "model_name": model_name,
                "random_state": self.random_state,
                "threshold": self.default_threshold,
                "training_rows": len(y_train),
                "validation_rows": len(y_validation),
                "feature_count": X_train.shape[1],
            })

            model.fit(X_train, y_train)

            # Validation input is converted only when required.
            if model_name == "HistGradientBoosting":
                X_validation = X_validation.toarray()

            metrics = self._evaluate(
                model,
                X_validation,
                y_validation,
            )

            for metric, value in metrics.items():
                mlflow.log_metric(metric, value)

            joblib.dump(model, model_path)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model",
            )

            mlflow.set_tag(
                "selection_metric",
                self.metric_name,
            )

            mlflow.set_tag(
                "evaluation_dataset",
                "validation",
            )

            logger.info(
                "%s | %s | PR-AUC=%.4f | ROC-AUC=%.4f | "
                "Precision=%.4f | Recall=%.4f | F1=%.4f",
                dataset_version,
                model_name,
                metrics["PR_AUC"],
                metrics["ROC_AUC"],
                metrics["Precision"],
                metrics["Recall"],
                metrics["F1_Score"],
            )

        return {
            "Dataset_Version": dataset_version,
            "Model": model_name,
            "Feature_Count": dataset["X_train"].shape[1],
            **metrics,
            "Model_Path": str(model_path),
        }

    def train_dataset(
        self,
        dataset_version: str,
    ) -> list[dict[str, Any]]:
        """Train all enabled models on one dataset version."""

        dataset = self._load_dataset(dataset_version)

        models = self._create_models(
            dataset["y_train"]
        )

        results = []

        for model_name, model in models.items():

            try:
                result = self._train_candidate(
                    dataset_version=dataset_version,
                    model_name=model_name,
                    model=model,
                    dataset=dataset,
                )

                if result is not None:
                    results.append(result)

            except Exception:
                logger.exception(
                    "Failed training %s on %s.",
                    model_name,
                    dataset_version,
                )

        if not results:
            raise ModelTrainingError(
                f"No models successfully trained for {dataset_version}."
            )

        return results

    def save_best_models(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """Select and copy the highest PR-AUC model for each dataset."""

        if results.empty:
            raise ModelTrainingError("No training results available.")

        best_rows = (
            results.sort_values(
                ["Dataset_Version", "PR_AUC", "ROC_AUC"],
                ascending=[True, False, False],
            )
            .groupby("Dataset_Version", as_index=False)
            .first()
        )

        for _, row in best_rows.iterrows():

            source = Path(row["Model_Path"])

            destination_dir = (
                self.model_directory / row["Dataset_Version"]
            )

            destination_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            destination = destination_dir / "best_model.joblib"

            joblib.copy if False else None

            import shutil
            shutil.copy2(source, destination)

            metadata = {
                "dataset_version": row["Dataset_Version"],
                "best_model": row["Model"],
                "selection_metric": "PR_AUC",
                "validation_pr_auc": float(row["PR_AUC"]),
                "validation_roc_auc": float(row["ROC_AUC"]),
                "threshold": self.default_threshold,
                "model_path": str(destination),
            }

            import json

            with (
                destination_dir / "best_model_metadata.json"
            ).open("w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4)

            logger.info(
                "Best model for %s: %s | PR-AUC=%.4f",
                row["Dataset_Version"],
                row["Model"],
                row["PR_AUC"],
            )

        return best_rows
