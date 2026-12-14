
"""Data splitting and preprocessing utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, save_npz

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


logger = logging.getLogger(__name__)


class PreprocessingError(Exception):
    """Raised when data splitting or preprocessing fails."""


@dataclass(frozen=True)
class DatasetSplit:
    """Container for a dataset's train, validation and test splits."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


class DataPreprocessor:
    """Split datasets and apply leakage-safe preprocessing."""

    def __init__(
        self,
        categorical_columns: list[str],
        target_column: str = "OUTCOME",
        test_size: float = 0.15,
        validation_size: float = 0.15,
        random_state: int = 42,
    ) -> None:

        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        if not 0 < validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1.")

        if test_size + validation_size >= 1:
            raise ValueError(
                "The combined test and validation sizes must be less than 1."
            )

        self.categorical_columns = categorical_columns
        self.target_column = target_column
        self.test_size = test_size
        self.validation_size = validation_size
        self.random_state = random_state

        self.preprocessor: ColumnTransformer | None = None

    def split_data(self, data: pd.DataFrame) -> DatasetSplit:
        """Create stratified training, validation and test datasets."""

        if self.target_column not in data.columns:
            raise PreprocessingError(
                f"Target column '{self.target_column}' not found."
            )

        if data[self.target_column].isna().any():
            raise PreprocessingError(
                "Target column contains missing values."
            )

        X = data.drop(columns=[self.target_column]).copy()
        y = data[self.target_column].copy()

        if set(y.unique()) != {0, 1}:
            raise PreprocessingError(
                "Expected binary target values 0 and 1."
            )

        if X.empty or X.shape[1] == 0:
            raise PreprocessingError("No input features available.")

        # First split: 85% development data, 15% test data.
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        # Calculate validation fraction relative to the remaining 85%.
        validation_fraction = (
            self.validation_size / (1 - self.test_size)
        )

        # Second split: 70% training, 15% validation overall.
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_train_val,
            y_train_val,
            test_size=validation_fraction,
            random_state=self.random_state,
            stratify=y_train_val,
        )

        logger.info(
            "Split completed | Train=%s | Validation=%s | Test=%s",
            X_train.shape,
            X_validation.shape,
            X_test.shape,
        )

        return DatasetSplit(
            X_train=X_train,
            X_validation=X_validation,
            X_test=X_test,
            y_train=y_train,
            y_validation=y_validation,
            y_test=y_test,
        )

    def _build_preprocessor(
        self,
        X_train: pd.DataFrame,
    ) -> ColumnTransformer:
        """Build preprocessing transformations from training features."""

        categorical_columns = [
            column
            for column in self.categorical_columns
            if column in X_train.columns
        ]

        numerical_columns = [
            column
            for column in X_train.columns
            if column not in categorical_columns
        ]

        # Prevent accidental treatment of text columns as numerical.
        invalid_numeric = [
            column
            for column in numerical_columns
            if not pd.api.types.is_numeric_dtype(X_train[column])
        ]

        if invalid_numeric:
            raise PreprocessingError(
                "Non-numerical columns missing from categorical configuration: "
                f"{invalid_numeric}"
            )

        transformers: list[tuple[str, Any, list[str]]] = []

        if numerical_columns:
            transformers.append(
                (
                    "numerical",
                    StandardScaler(),
                    numerical_columns,
                )
            )

        if categorical_columns:
            transformers.append(
                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                        dtype=np.float32,
                    ),
                    categorical_columns,
                )
            )

        if not transformers:
            raise PreprocessingError(
                "No valid numerical or categorical features found."
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=1.0,
            verbose_feature_names_out=True,
        )

    @staticmethod
    def _to_sparse_matrix(data: Any) -> csr_matrix:
        """Convert transformed features to a CSR sparse matrix."""

        if hasattr(data, "tocsr"):
            return data.tocsr().astype(np.float32)

        return csr_matrix(
            np.asarray(data, dtype=np.float32)
        )

    def fit_transform(
        self,
        split: DatasetSplit,
    ) -> dict[str, csr_matrix]:
        """Fit transformations on training data and transform all splits."""

        self.preprocessor = self._build_preprocessor(
            split.X_train
        )

        logger.info("Fitting preprocessor on training data only.")

        X_train = self.preprocessor.fit_transform(
            split.X_train
        )

        X_validation = self.preprocessor.transform(
            split.X_validation
        )

        X_test = self.preprocessor.transform(
            split.X_test
        )

        transformed = {
            "X_train": self._to_sparse_matrix(X_train),
            "X_validation": self._to_sparse_matrix(X_validation),
            "X_test": self._to_sparse_matrix(X_test),
        }

        logger.info(
            "Preprocessing completed | Transformed features=%d",
            transformed["X_train"].shape[1],
        )

        return transformed

    def save_outputs(
        self,
        split: DatasetSplit,
        transformed: dict[str, csr_matrix],
        output_directory: Path,
    ) -> None:
        """Save transformed features, targets and fitted preprocessor."""

        if self.preprocessor is None:
            raise PreprocessingError(
                "Preprocessor has not been fitted."
            )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save transformed feature matrices.
        for name, matrix in transformed.items():
            save_npz(
                output_directory / f"{name}.npz",
                matrix,
            )

        # Save target vectors separately.
        targets = {
            "y_train": split.y_train,
            "y_validation": split.y_validation,
            "y_test": split.y_test,
        }

        for name, target in targets.items():
            target.to_frame(
                name=self.target_column
            ).to_parquet(
                output_directory / f"{name}.parquet",
                index=False,
            )

        # Save fitted preprocessing pipeline.
        joblib.dump(
            self.preprocessor,
            output_directory / "preprocessor.joblib",
        )

        # Save transformed feature names.
        feature_names = (
            self.preprocessor.get_feature_names_out().tolist()
        )

        pd.DataFrame(
            {"feature_name": feature_names}
        ).to_csv(
            output_directory / "transformed_feature_names.csv",
            index=False,
        )

        logger.info(
            "Preprocessed dataset saved: %s",
            output_directory,
        )
