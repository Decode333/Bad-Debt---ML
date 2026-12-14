
import logging
from collections.abc import Mapping, Sequence

import pandas as pd

from src.data.analyse_data import DataAnalyzer

LOGGER = logging.getLogger(__name__)


class DataProcessor:
    """Process and combine source datasets."""

    def __init__(
        self,
        merge_key: str = "Customer",
        merge_how: str = "inner",
        duplicate_keep: str = "first",
    ) -> None:
        self.merge_key = merge_key
        self.merge_how = merge_how
        self.duplicate_keep = duplicate_keep

        self.analyzer = DataAnalyzer()

    def merge_data(
        self,
        datasets: Mapping[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Merge datasets using the configured customer key.

        The first dataset is used as the base dataset.
        Subsequent datasets are merged into it.
        """

        if not datasets:
            raise ValueError("No datasets supplied for merging.")

        if "Data" not in datasets:
            raise KeyError(
                "The base dataset 'Data' is not present."
            )

        merged_data = datasets["Data"].copy()

        if self.merge_key not in merged_data.columns:
            raise KeyError(
                f"Merge key '{self.merge_key}' is missing "
                "from the base dataset."
            )

        for name, dataframe in datasets.items():

            if name == "Data":
                continue

            if self.merge_key not in dataframe.columns:
                raise KeyError(
                    f"Merge key '{self.merge_key}' is missing "
                    f"from dataset '{name}'."
                )

            LOGGER.info(
                "Merging dataset '%s' using %s join.",
                name,
                self.merge_how,
            )

            merged_data = pd.merge(
                merged_data,
                dataframe.copy(),
                on=self.merge_key,
                how=self.merge_how,
                suffixes=("", f"_{name}"),
                sort=False,
            )

            LOGGER.info(
                "Shape after merging '%s': %s",
                name,
                merged_data.shape,
            )

        LOGGER.info(
            "Final merged dataset shape: %s",
            merged_data.shape,
        )

        return merged_data

    def remove_duplicate_customers(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Remove duplicate customer records."""

        if self.merge_key not in data.columns:
            raise KeyError(
                f"Duplicate-check column '{self.merge_key}' "
                "is missing."
            )

        self.analyzer.duplicate_check(
            data,
            self.merge_key,
        )

        result = data.drop_duplicates(
            subset=[self.merge_key],
            keep=self.duplicate_keep,
        ).reset_index(drop=True)

        removed_count = len(data) - len(result)

        LOGGER.info(
            "Removed %d duplicate customer records. "
            "Final shape: %s",
            removed_count,
            result.shape,
        )

        return result

    @staticmethod
    def drop_columns(
        data: pd.DataFrame,
        columns: Sequence[str],
        strict: bool = False,
    ) -> pd.DataFrame:
        """
        Drop specified columns without modifying the input.

        strict=True raises an error if any requested column
        does not exist.
        """

        requested_columns = list(columns)

        missing_columns = [
            column
            for column in requested_columns
            if column not in data.columns
        ]

        if strict and missing_columns:
            raise KeyError(
                f"Columns not found: {missing_columns}"
            )

        existing_columns = [
            column
            for column in requested_columns
            if column in data.columns
        ]

        result = data.drop(
            columns=existing_columns,
            errors="ignore",
        ).copy()

        LOGGER.info(
            "Dropped columns: %s",
            existing_columns,
        )

        return result
