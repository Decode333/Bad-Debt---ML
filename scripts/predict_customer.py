
"""Run bad-debt predictions using a customer ID or feature CSV."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from src.models.predictor import BadDebtPredictor


ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_BUNDLE = (
    ROOT_DIR / "models/production/bad_debt_model_bundle.joblib"
)

DEFAULT_LOOKUP = (
    ROOT_DIR
    / "data/processed/features/V6_Combined_customer_lookup.parquet"
)

DEFAULT_OUTPUT = (
    ROOT_DIR / "artifacts/reports/customer_predictions.csv"
)

CUSTOMER_COLUMN = "Customer"
TARGET_COLUMN = "OUTCOME"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Predict bad-debt risk for customer records."
    )

    prediction_source = parser.add_mutually_exclusive_group(
        required=True
    )

    prediction_source.add_argument(
        "--customer-id",
        type=str,
        help="Customer ID to look up in the saved V6 dataset.",
    )

    prediction_source.add_argument(
        "--input",
        type=Path,
        help="CSV containing engineered customer features.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV path.",
    )

    parser.add_argument(
        "--bundle",
        type=Path,
        default=DEFAULT_BUNDLE,
        help="Production model bundle path.",
    )

    parser.add_argument(
        "--lookup",
        type=Path,
        default=DEFAULT_LOOKUP,
        help="Saved customer lookup Parquet file.",
    )

    return parser.parse_args()


def normalize_customer_id(value: object) -> str:
    """Normalize numeric customer IDs without removing leading zeros."""

    if pd.isna(value):
        return ""

    customer_id = str(value).strip()

    # Handle numeric IDs read from Excel/Parquet as floating-point values.
    if re.fullmatch(r"\d+\.0+", customer_id):
        customer_id = customer_id.split(".")[0]

    return customer_id


def load_customer_features(
    customer_id: str,
    lookup_path: Path,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Retrieve one customer's V6 features from the lookup dataset."""

    if not lookup_path.exists():
        raise FileNotFoundError(
            f"Customer lookup dataset not found: {lookup_path}. "
            "Run 'python -m scripts.build_features' first."
        )

    logger.info("Loading customer lookup dataset: %s", lookup_path)

    lookup_data = pd.read_parquet(lookup_path)

    required_columns = [
        CUSTOMER_COLUMN,
        *feature_columns,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in lookup_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Lookup dataset is missing required columns: {missing_columns}"
        )

    requested_id = normalize_customer_id(customer_id)

    if not requested_id:
        raise ValueError("Customer ID cannot be empty.")

    normalized_ids = lookup_data[CUSTOMER_COLUMN].map(
        normalize_customer_id
    )

    matching_rows = lookup_data.loc[
        normalized_ids == requested_id
    ]

    if matching_rows.empty:
        raise ValueError(
            f"Customer ID '{customer_id}' was not found in "
            f"{lookup_path.name}."
        )

    if len(matching_rows) > 1:
        raise ValueError(
            f"Customer ID '{customer_id}' has {len(matching_rows)} "
            "matching records. Prediction stopped to avoid selecting "
            "an arbitrary record."
        )

    # Select only the exact features expected by the trained model.
    customer_features = matching_rows.loc[
        :,
        feature_columns,
    ].copy()

    logger.info(
        "Customer found | ID=%s | Features=%d",
        customer_id,
        customer_features.shape[1],
    )

    return customer_features


def main() -> None:
    """Load model, retrieve customer features and generate prediction."""

    args = parse_arguments()

    predictor = BadDebtPredictor(args.bundle)

    if args.customer_id is not None:

        logger.info(
            "Starting customer-level prediction | Customer ID=%s",
            args.customer_id,
        )

        customer_features = load_customer_features(
            customer_id=args.customer_id,
            lookup_path=args.lookup,
            feature_columns=predictor.feature_columns,
        )

        predictions = predictor.predict(customer_features)

        predictions.insert(
            0,
            CUSTOMER_COLUMN,
            args.customer_id,
        )

    else:

        if not args.input.exists():
            raise FileNotFoundError(
                f"Input file not found: {args.input}"
            )

        logger.info("Reading customer feature CSV: %s", args.input)

        customer_data = pd.read_csv(args.input)

        if customer_data.empty:
            raise ValueError(
                "Input CSV contains no customer records."
            )

        logger.info(
            "Input loaded | Rows=%d | Columns=%d",
            customer_data.shape[0],
            customer_data.shape[1],
        )

        predictions = predictor.predict(customer_data)

        if CUSTOMER_COLUMN in customer_data.columns:
            predictions.insert(
                0,
                CUSTOMER_COLUMN,
                customer_data[CUSTOMER_COLUMN].values,
            )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        args.output,
        index=False,
    )

    logger.info("Predictions saved: %s", args.output)

    logger.info(
        "High-risk customers: %d",
        (predictions["Risk_Flag"] == "High Risk").sum(),
    )

    logger.info(
        "Lower-risk customers: %d",
        (predictions["Risk_Flag"] == "Lower Risk").sum(),
    )

    logger.info("Prediction completed successfully.")

    print("\nPrediction results:")
    print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
