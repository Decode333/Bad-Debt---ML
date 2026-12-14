
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils.paths import ProjectPaths

LOGGER = logging.getLogger(__name__)


class DataAnalyzer:
    """Perform reusable exploratory data analysis operations."""

    @staticmethod
    def duplicate_check(
        data: pd.DataFrame,
        column: str,
    ) -> dict[str, int]:
        """Analyze duplicate records for a specified column."""

        if column not in data.columns:
            raise KeyError(
                f"Column '{column}' does not exist."
            )

        duplicate_data = data.loc[
            data.duplicated(
                subset=[column],
                keep=False,
            )
        ].sort_values(column)

        summary = {
            "unique_duplicate_values": int(
                duplicate_data[column].nunique()
            ),
            "duplicate_records": int(
                len(duplicate_data)
            ),
        }

        LOGGER.info(
            "Unique duplicate %s values: %d",
            column,
            summary["unique_duplicate_values"],
        )

        LOGGER.info(
            "Total duplicate records: %d",
            summary["duplicate_records"],
        )

        return summary

    @staticmethod
    def check_missing_values(
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return missing-value counts and percentages."""

        if data.empty:
            raise ValueError(
                "Cannot analyze missing values in an empty dataset."
            )

        missing_count = data.isna().sum()

        missing_percentage = (
            missing_count / len(data)
        ) * 100

        summary = pd.DataFrame(
            {
                "Missing_Count": missing_count,
                "Missing_Percentage": missing_percentage,
            }
        )

        summary = summary.loc[
            summary["Missing_Count"] > 0
        ].sort_values(
            by="Missing_Count",
            ascending=False,
        )

        LOGGER.info(
            "Columns containing missing values: %d",
            len(summary),
        )

        return summary

    @staticmethod
    def make_barplot(
        data: pd.DataFrame,
        x: str,
        y: str,
        title: str,
        title_suffix: str = "",
        figsize: tuple[int, int] = (14, 6),
    ) -> plt.Figure | None:
        """Create a bar plot from a summary DataFrame."""

        if data.empty:
            LOGGER.info(
                "No data available for plot '%s'.",
                title,
            )
            return None

        if x not in data.columns or y not in data.columns:
            raise KeyError(
                f"Plot columns '{x}' and '{y}' must exist."
            )

        figure, axis = plt.subplots(
            figsize=figsize,
        )

        sns.barplot(
            data=data,
            x=x,
            y=y,
            ax=axis,
        )

        plot_title = (
            f"{title} ({title_suffix})"
            if title_suffix
            else title
        )

        axis.set_title(plot_title)
        axis.set_xlabel(x)
        axis.set_ylabel(y)
        axis.tick_params(
            axis="x",
            rotation=90,
        )

        figure.tight_layout()

        return figure

    @staticmethod
    def save_and_close_fig(
        figure: plt.Figure | None,
        filename: str,
        output_dir: str | Path | None = None,
        dpi: int = 150,
    ) -> Path | None:
        """Save a plot and release its resources."""

        if figure is None:
            LOGGER.info(
                "No figure supplied for '%s'.",
                filename,
            )
            return None

        destination = (
            Path(output_dir)
            if output_dir
            else ProjectPaths.PLOTS_DIR
        )

        destination = ProjectPaths.resolve(destination)
        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        filepath = destination / f"{filename}.png"

        try:
            figure.savefig(
                filepath,
                bbox_inches="tight",
                dpi=dpi,
            )

            LOGGER.info(
                "Saved plot: %s",
                filepath,
            )

            return filepath

        finally:
            plt.close(figure)
