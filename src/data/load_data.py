
import logging
from pathlib import Path
from typing import Mapping

import pandas as pd

from src.utils.paths import ProjectPaths

LOGGER = logging.getLogger(__name__)


class DataLoadingError(Exception):
    """Raised when a source dataset cannot be loaded."""


class DataLoader:
    """Load and validate raw Excel datasets."""

    def __init__(
        self,
        merge_key: str = "Customer",
        excel_engine: str = "openpyxl",
    ) -> None:
        self.merge_key = merge_key
        self.excel_engine = excel_engine

    def read_data_files(
        self,
        files: Mapping[str, str | Path],
    ) -> dict[str, pd.DataFrame]:
        """
        Load multiple Excel files.

        Parameters
        ----------
        files:
            Mapping of dataset names to file paths.

        Returns
        -------
        dict[str, pd.DataFrame]
            Loaded datasets indexed by their configured names.
        """

        if not files:
            raise ValueError("No input files were provided.")

        files_data: dict[str, pd.DataFrame] = {}

        for name, filepath in files.items():
            resolved_path = ProjectPaths.resolve(filepath)

            LOGGER.info("Loading dataset: %s", name)
            LOGGER.debug("Source file: %s", resolved_path)

            if not resolved_path.exists():
                raise FileNotFoundError(
                    f"Input file does not exist: {resolved_path}"
                )

            try:
                data = pd.read_excel(
                    resolved_path,
                    engine=self.excel_engine,
                )

                data = self._normalize_object_columns(data)
                data = self._normalize_columns(data)

            except Exception as exc:
                raise DataLoadingError(
                    f"Failed to read dataset '{name}' "
                    f"from '{resolved_path}'."
                ) from exc

            # data = self._normalize_columns(data)

            self._validate_customer_column(data, name)

            missing_customer_count = int(
                data[self.merge_key].isna().sum()
            )

            if missing_customer_count:
                LOGGER.warning(
                    "Dataset '%s' contains %d rows with missing %s. "
                    "These rows will be removed.",
                    name,
                    missing_customer_count,
                    self.merge_key,
                )

                data = data.loc[
                    data[self.merge_key].notna()
                ].copy()

            LOGGER.info(
                "Loaded dataset '%s': %d rows, %d columns",
                name,
                data.shape[0],
                data.shape[1],
            )

            files_data[name] = data

        return files_data

    @staticmethod
    def _normalize_object_columns(
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Normalize object columns for safe pandas and PyArrow serialization."""

        result = data.copy()

        for column in result.select_dtypes(include=["object"]).columns:
            if column == "Customer":
                continue

            series = result[column].map(
                lambda value: (
                    value.decode("utf-8", errors="replace")
                    if isinstance(value, (bytes, bytearray))
                    else value
                )
            )

            # Infer homogeneous numeric columns, while converting mixed
            # string/numeric columns to pandas' consistent string dtype.
            series = series.infer_objects()

            if series.dtype == "object":
                series = series.astype("string")

            result[column] = series

        return result

    @staticmethod
    def _normalize_columns(
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Strip whitespace from column names."""

        data = data.copy()
        normalized_columns = data.columns.astype(str).str.strip()

        if normalized_columns.duplicated().any():
            duplicates = normalized_columns[
                normalized_columns.duplicated()
            ].tolist()

            raise ValueError(
                f"Duplicate column names after normalization: "
                f"{duplicates}"
            )

        data.columns = normalized_columns

        return data

    def _validate_customer_column(
        self,
        data: pd.DataFrame,
        dataset_name: str,
    ) -> None:
        """Ensure that the required merge key exists."""

        if self.merge_key not in data.columns:
            raise KeyError(
                f"Required column '{self.merge_key}' is missing "
                f"from dataset '{dataset_name}'."
            )
