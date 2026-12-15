
"""Package the selected V6 CatBoost model for production inference."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


ROOT_DIR = Path.cwd()

MODEL_PATH = ROOT_DIR / "models/V6_Combined/best_model.joblib"
PREPROCESSOR_PATH = (
    ROOT_DIR
    / "data/processed/splits/V6_Combined/preprocessor.joblib"
)

OUTPUT_DIR = ROOT_DIR / "models/production"
BUNDLE_PATH = OUTPUT_DIR / "bad_debt_model_bundle.joblib"
TEMPLATE_PATH = OUTPUT_DIR / "prediction_input_template.csv"
METADATA_PATH = ROOT_DIR / "artifacts/reports/model_metadata.json"

THRESHOLD = 0.50
RANDOM_STATE = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


def contains_one_hot_encoder(transformer: Any) -> bool:
    """Check whether a fitted transformer contains OneHotEncoder."""

    if isinstance(transformer, OneHotEncoder):
        return True

    if isinstance(transformer, Pipeline):
        return any(
            isinstance(step, OneHotEncoder)
            for _, step in transformer.steps
        )

    return False


def resolve_columns(
    selector: Any,
    feature_columns: list[str],
) -> list[str]:
    """Resolve a ColumnTransformer column selector."""

    if isinstance(selector, str):
        return [selector]

    if isinstance(selector, slice):
        return feature_columns[selector]

    selected = np.asarray(selector)

    if selected.dtype == bool:
        return [
            column
            for column, selected_flag in zip(
                feature_columns, selected
            )
            if selected_flag
        ]

    return [feature_columns[int(index)] if isinstance(index, (int, np.integer))
            else str(index) for index in selected.tolist()]


def get_categorical_columns(preprocessor: Any) -> list[str]:
    """Identify categorical input columns from the fitted preprocessor."""

    categorical_columns: list[str] = []
    feature_columns = list(preprocessor.feature_names_in_)

    for _, transformer, selector in preprocessor.transformers_:
        if transformer == "drop":
            continue

        if contains_one_hot_encoder(transformer):
            categorical_columns.extend(
                resolve_columns(selector, feature_columns)
            )

    return list(dict.fromkeys(categorical_columns))


def main() -> None:
    """Create the production model bundle and input template."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {PREPROCESSOR_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading selected model and fitted preprocessor.")

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "The fitted preprocessor does not expose feature_names_in_. "
            "Cannot safely determine the original input feature columns."
        )

    feature_columns = list(preprocessor.feature_names_in_)
    categorical_columns = get_categorical_columns(preprocessor)

    if not hasattr(model, "predict_proba"):
        raise TypeError("Selected model does not support predict_proba().")

    model_classes = list(getattr(model, "classes_", []))

    if 1 not in model_classes:
        raise ValueError(
            f"Expected positive class 1, found classes: {model_classes}"
        )

    metadata = {
        "project": "Bad Debt Prediction",
        "dataset_version": "V6_Combined",
        "model_name": "CatBoost",
        "target_column": "OUTCOME",
        "positive_class": 1,
        "positive_class_label": "Bad",
        "threshold": THRESHOLD,
        "feature_count": len(feature_columns),
        "categorical_feature_count": len(categorical_columns),
        "numerical_missing_value_imputation": "None",
        "categorical_missing_value_label": "__MISSING__",
        "validation_pr_auc": 0.289694,
        "test_pr_auc": 0.266953,
        "test_roc_auc": 0.759310,
        "test_precision": 0.182813,
        "test_recall": 0.623862,
        "random_state": RANDOM_STATE,
    }

    bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "threshold": THRESHOLD,
        "metadata": metadata,
    }

    joblib.dump(bundle, BUNDLE_PATH, compress=3)

    # Blank template: fill in one row per customer.
    template = pd.DataFrame(
        [{column: pd.NA for column in feature_columns}]
    )

    template.to_csv(TEMPLATE_PATH, index=False)

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    logger.info("Model bundle saved: %s", BUNDLE_PATH)
    logger.info("Input template saved: %s", TEMPLATE_PATH)
    logger.info("Metadata saved: %s", METADATA_PATH)
    logger.info("Feature count: %d", len(feature_columns))
    logger.info("Categorical feature count: %d", len(categorical_columns))
    logger.info("Packaging completed successfully.")


if __name__ == "__main__":
    main()
