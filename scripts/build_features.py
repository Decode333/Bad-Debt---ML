
"""Build and persist feature datasets and customer lookup data."""

from __future__ import annotations

import logging

import pandas as pd

from src.features import FeatureBuilder
from src.utils import Config, ProjectPaths, setup_logging


LOGGER = logging.getLogger(__name__)

CUSTOMER_COLUMN = "Customer"
TARGET_COLUMN = "OUTCOME"
LOOKUP_FILENAME = "V6_Combined_customer_lookup.parquet"


def run_feature_engineering() -> None:
    """Build feature datasets and preserve customer-to-feature mapping."""

    setup_logging()

    config = Config()
    paths = ProjectPaths()

    input_path = paths.resolve(
        "data/processed/merged_data.parquet"
    )

    output_dir = paths.resolve(
        "data/processed/features"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOGGER.info("Starting feature engineering.")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {input_path}"
        )

    data = pd.read_parquet(input_path)

    if CUSTOMER_COLUMN not in data.columns:
        raise ValueError(
            f"Required identifier column '{CUSTOMER_COLUMN}' "
            "is missing from merged data."
        )

    builder = FeatureBuilder(
        config_path=paths.resolve("config/features.yaml"),
        target_column=config.get("data.target.column"),
        identifier_columns=config.get(
            "data.identifier_columns"
        ),
    )

    datasets = builder.build_all_versions(data)

    summary = []

    for name, dataset in datasets.items():

        # Preserve the existing training dataset format.
        output_data = dataset.X.copy()
        output_data[dataset.y.name] = dataset.y

        output_path = output_dir / f"{name}.parquet"

        output_data.to_parquet(
            output_path,
            index=False,
        )

        summary.append({
            "Dataset_Version": name,
            "Records": dataset.record_count,
            "Features": dataset.feature_count,
            "Good": int((dataset.y == 0).sum()),
            "Bad": int((dataset.y == 1).sum()),
            "Output_File": str(output_path),
        })

        LOGGER.info(
            "Saved dataset %s to %s",
            name,
            output_path,
        )

    # Create a separate lookup dataset for customer-level prediction.
    v6_dataset = datasets.get("V6_Combined")

    if v6_dataset is None:
        raise ValueError(
            "V6_Combined dataset was not generated."
        )

    # Use the same target preparation process to preserve row alignment.
    feature_data, target = builder.prepare_target(data)

    lookup_data = feature_data.loc[
        v6_dataset.X.index,
        [CUSTOMER_COLUMN],
    ].copy()

    lookup_data = pd.concat(
        [
            lookup_data,
            v6_dataset.X,
            target.rename(TARGET_COLUMN),
        ],
        axis=1,
    )

    if lookup_data[CUSTOMER_COLUMN].isna().any():
        raise ValueError(
            "Customer lookup dataset contains missing customer IDs."
        )

    duplicate_count = int(
        lookup_data[CUSTOMER_COLUMN].duplicated().sum()
    )

    if duplicate_count:
        raise ValueError(
            f"Customer lookup dataset contains {duplicate_count} "
            "duplicate customer IDs. Resolve duplicates before "
            "enabling customer-level prediction."
        )

    lookup_path = output_dir / LOOKUP_FILENAME

    lookup_data.to_parquet(
        lookup_path,
        index=False,
    )

    LOGGER.info(
        "Customer lookup dataset saved: %s | rows=%d | features=%d",
        lookup_path,
        len(lookup_data),
        v6_dataset.feature_count,
    )

    summary_df = pd.DataFrame(summary)

    summary_path = output_dir / "dataset_summary.csv"

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    LOGGER.info("Feature engineering completed.")
    LOGGER.info("\n%s", summary_df.to_string(index=False))


if __name__ == "__main__":
    run_feature_engineering()
