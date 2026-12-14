
"""Production prediction interface for the bad-debt model."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


class BadDebtPredictor:
    """Generate bad-debt risk predictions using packaged model artifacts."""

    def __init__(self, bundle_path: str | Path) -> None:
        self.bundle_path = Path(bundle_path)

        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found: {self.bundle_path}"
            )

        bundle: dict[str, Any] = joblib.load(self.bundle_path)

        required_keys = {
            "model",
            "preprocessor",
            "feature_columns",
            "categorical_columns",
            "threshold",
            "metadata",
        }

        missing_keys = required_keys.difference(bundle)

        if missing_keys:
            raise ValueError(
                f"Invalid model bundle. Missing keys: {sorted(missing_keys)}"
            )

        self.model = bundle["model"]
        self.preprocessor = bundle["preprocessor"]
        self.feature_columns = list(bundle["feature_columns"])
        self.categorical_columns = set(bundle["categorical_columns"])
        self.threshold = float(bundle["threshold"])
        self.metadata = bundle["metadata"]

        if not 0 < self.threshold < 1:
            raise ValueError("Threshold must be between 0 and 1.")

        if not hasattr(self.model, "predict_proba"):
            raise TypeError("Loaded model does not support predict_proba().")

        classes = list(getattr(self.model, "classes_", []))

        if 1 not in classes:
            raise ValueError(
                f"Model does not contain positive class 1. Classes: {classes}"
            )

        self.positive_class_index = classes.index(1)

        logger.info(
            "Loaded model bundle | Dataset=%s | Model=%s | Features=%d",
            self.metadata.get("dataset_version"),
            self.metadata.get("model_name"),
            len(self.feature_columns),
        )

    def _validate_input(self, data: pd.DataFrame) -> pd.DataFrame:
        """Validate and align incoming engineered customer features."""

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if data.empty:
            raise ValueError("Input DataFrame is empty.")

        if data.columns.duplicated().any():
            duplicates = data.columns[data.columns.duplicated()].tolist()
            raise ValueError(f"Duplicate input columns: {duplicates}")

        missing_columns = [
            column
            for column in self.feature_columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                "Required model features are missing: "
                f"{missing_columns}"
            )

        # Ignore unrelated columns, but preserve the training column order.
        aligned = data.loc[:, self.feature_columns].copy()

        # Preserve numerical NaNs. Only categorical nulls receive the
        # missing-category label used during training.
        for column in self.categorical_columns:
            if column in aligned.columns:
                aligned[column] = (
                    aligned[column]
                    .astype("object")
                    .where(aligned[column].notna(), "__MISSING__")
                )

        return aligned

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return bad-debt probabilities and risk recommendations."""

        features = self._validate_input(data)

        transformed = self.preprocessor.transform(features)

        probabilities = self.model.predict_proba(transformed)[
            :, self.positive_class_index
        ]

        if not np.isfinite(probabilities).all():
            raise ValueError("Model generated invalid prediction probabilities.")

        risk_flags = probabilities >= self.threshold

        results = pd.DataFrame(
            {
                "Bad_Debt_Probability": probabilities,
                "Risk_Flag": np.where(
                    risk_flags,
                    "High Risk",
                    "Lower Risk",
                ),
                "Recommended_Action": np.where(
                    risk_flags,
                    "Manual Credit Review",
                    "Continue Standard Assessment",
                ),
            },
            index=data.index,
        )

        results["Bad_Debt_Probability"] = (
            results["Bad_Debt_Probability"].round(6)
        )

        return results
