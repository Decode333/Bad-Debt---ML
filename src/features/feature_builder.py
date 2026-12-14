
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

LOGGER = logging.getLogger(__name__)


class FeatureEngineeringError(Exception):
    """Raised when feature engineering validation fails."""


@dataclass(frozen=True)
class FeatureDataset:
    """Container for a feature dataset and its target."""

    name: str
    X: pd.DataFrame
    y: pd.Series

    @property
    def feature_count(self) -> int:
        return self.X.shape[1]

    @property
    def record_count(self) -> int:
        return self.X.shape[0]


class FeatureBuilder:
    """Build target and configured feature dataset versions."""

    def __init__(
        self,
        config_path: str | Path,
        target_column: str = "OUTCOME",
        identifier_columns: list[str] | None = None,
    ) -> None:

        self.config_path = Path(config_path)
        self.target_column = target_column

        self.identifier_columns = identifier_columns or [
            "Customer",
            "_merge",
        ]

        self.config = self._load_config()

        self.categorical_columns = self.config.get(
            "categorical_columns", []
        )

        self.missing_category_label = self.config.get(
            "missing_category_label",
            "__MISSING__",
        )

    def _load_config(self) -> dict[str, Any]:
        """Load YAML feature configuration."""

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Feature configuration not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        required_sections = [
            "feature_groups",
            "dataset_versions",
        ]

        for section in required_sections:
            if section not in config:
                raise FeatureEngineeringError(
                    f"Missing configuration section: {section}"
                )

        return config

    def prepare_target(
        self,
        data: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Convert OUTCOME into binary target and exclude rejected rows."""

        if self.target_column not in data.columns:
            raise FeatureEngineeringError(
                f"Target column '{self.target_column}' not found."
            )

        working_data = data.copy()

        target = (
            working_data[self.target_column]
            .astype("string")
            .str.strip()
        )

        normalized_target = target.str.casefold()

        rejected_mask = (
            normalized_target == "rejected - policy decline"
        )

        rejected_count = int(rejected_mask.sum())

        if rejected_count:
            working_data = working_data.loc[
                ~rejected_mask
            ].copy()

            normalized_target = normalized_target.loc[
                ~rejected_mask
            ]

            LOGGER.info(
                "Excluded %d policy-declined records.",
                rejected_count,
            )

        target_mapping = {
            "good": 0,
            "bad": 1,
        }

        y = normalized_target.map(target_mapping)

        if y.isna().any():
            unexpected = (
                target.loc[y.isna()]
                .drop_duplicates()
                .tolist()
            )

            raise FeatureEngineeringError(
                f"Unexpected or missing target values: {unexpected}"
            )

        y = y.astype("int8").rename(self.target_column)

        working_data = working_data.drop(
            columns=[self.target_column]
        )

        if y.nunique() != 2:
            raise FeatureEngineeringError(
                "Both Good and Bad classes must be present."
            )

        LOGGER.info(
            "Target distribution | Good=%d | Bad=%d",
            int((y == 0).sum()),
            int((y == 1).sum()),
        )

        return working_data, y

    def get_feature_columns(
        self,
        data: pd.DataFrame,
    ) -> list[str]:
        """Return eligible model features, excluding identifiers and target."""

        excluded = set(self.identifier_columns)
        excluded.add(self.target_column)

        excluded.update(
            self.config.get("feature_exclude_columns", [])
        )

        return [
            column
            for column in data.columns
            if column not in excluded
        ]

    @staticmethod
    def valid_features(
        columns: list[str],
        feature_columns: list[str],
    ) -> list[str]:
        """Deduplicate columns and retain available feature columns."""

        available = set(feature_columns)

        return [
            column
            for column in dict.fromkeys(columns)
            if column in available
        ]

    def build_version_columns(
        self,
        data: pd.DataFrame,
        feature_columns: list[str],
    ) -> dict[str, list[str]]:
        """Construct feature lists for all configured versions."""

        groups = self.config["feature_groups"]
        versions = self.config["dataset_versions"]

        account_suffixes = self.config.get(
            "account_amount_suffixes", []
        )

        account_amount_features = [
            column
            for column in feature_columns
            if any(
                column.endswith(suffix)
                for suffix in account_suffixes
            )
        ]

        LOGGER.info(
            "Discovered %d account amount features.",
            len(account_amount_features),
        )

        datasets: dict[str, list[str]] = {}

        for version_name, definition in versions.items():

            if definition.get("include_all_features", False):
                candidate_columns = feature_columns.copy()

            else:
                candidate_columns = []

                group_names = (
                    definition.get("groups", [])
                    + definition.get("additional_groups", [])
                )

                for group_name in group_names:
                    if group_name not in groups:
                        raise FeatureEngineeringError(
                            f"Unknown feature group '{group_name}' "
                            f"in dataset '{version_name}'."
                        )

                    candidate_columns.extend(groups[group_name])

                if definition.get("include_account_amounts", False):
                    candidate_columns.extend(
                        account_amount_features
                    )

                candidate_columns.extend(
                    definition.get("extra_columns", [])
                )

            selected_columns = self.valid_features(
                columns=candidate_columns,
                feature_columns=feature_columns,
            )

            expected_count = definition.get("expected_count")

            if (
                expected_count is not None
                and len(selected_columns) != expected_count
            ):
                raise FeatureEngineeringError(
                    f"{version_name}: expected {expected_count} "
                    f"features, but found {len(selected_columns)}. "
                    "Check FEATURE_COLUMNS and the source column names."
                )

            if not selected_columns:
                raise FeatureEngineeringError(
                    f"{version_name} has no valid features."
                )

            datasets[version_name] = selected_columns

            LOGGER.info(
                "%s: %d features",
                version_name,
                len(selected_columns),
            )

        return datasets

    def build_dataset(
        self,
        data: pd.DataFrame,
        y: pd.Series,
        name: str,
        columns: list[str],
    ) -> FeatureDataset:
        """Build one dataset with categorical missing-value handling."""

        X = data.loc[:, columns].copy()

        selected_categorical = [
            column
            for column in columns
            if column in self.categorical_columns
        ]

        for column in selected_categorical:
            X[column] = (
                X[column]
                .astype("string")
                .fillna(self.missing_category_label)
                .astype(str)
            )

        non_numeric_columns = [
            column
            for column in columns
            if column not in selected_categorical
            and not pd.api.types.is_numeric_dtype(X[column])
        ]

        if non_numeric_columns:
            raise FeatureEngineeringError(
                f"{name} contains non-numeric columns not declared "
                f"as categorical: {non_numeric_columns}"
            )

        if not X.index.equals(y.index):
            raise FeatureEngineeringError(
                f"{name}: feature and target indexes do not match."
            )

        LOGGER.info(
            "%s created | rows=%d | features=%d | "
            "categorical=%d | numerical=%d",
            name,
            len(X),
            X.shape[1],
            len(selected_categorical),
            X.shape[1] - len(selected_categorical),
        )

        return FeatureDataset(
            name=name,
            X=X,
            y=y.copy(),
        )

    def build_all_versions(
        self,
        data: pd.DataFrame,
    ) -> dict[str, FeatureDataset]:
        """Build all configured dataset versions."""

        feature_data, y = self.prepare_target(data)

        feature_columns = self.get_feature_columns(
            feature_data
        )

        version_columns = self.build_version_columns(
            data=feature_data,
            feature_columns=feature_columns,
        )

        datasets: dict[str, FeatureDataset] = {}

        for version_name, columns in version_columns.items():

            datasets[version_name] = self.build_dataset(
                data=feature_data,
                y=y,
                name=version_name,
                columns=columns,
            )

        LOGGER.info(
            "Successfully created %d feature datasets.",
            len(datasets),
        )

        return datasets
