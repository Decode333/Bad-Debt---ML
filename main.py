
import logging
import sys

from src.data import DataLoader, DataProcessor, DataAnalyzer
from src.utils import Config, ProjectPaths, setup_logging


def run_data_pipeline() -> None:
    """Execute the initial raw-data processing pipeline."""

    config = Config()

    setup_logging()

    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("Starting Bad Debt Prediction Pipeline")
    logger.info("=" * 60)

    try:
        ProjectPaths.create_directories()

        merge_key = config.get(
            "data.merge.key",
            "Customer",
        )

        merge_how = config.get(
            "data.merge.how",
            "inner",
        )

        duplicate_keep = config.get(
            "data.duplicate_handling.keep",
            "first",
        )

        files = config.get("data.files")

        if not isinstance(files, dict) or not files:
            raise ValueError(
                "No input files configured in config.yaml."
            )

        # Step 1: Load source files.
        loader = DataLoader(
            merge_key=merge_key,
        )

        datasets = loader.read_data_files(files)

        # Step 2: Merge source datasets.
        processor = DataProcessor(
            merge_key=merge_key,
            merge_how=merge_how,
            duplicate_keep=duplicate_keep,
        )

        merged_data = processor.merge_data(datasets)

        # Step 3: Remove duplicate customers.
        processed_data = processor.remove_duplicate_customers(
            merged_data,
        )

        logger.info(
            "Processed dataset shape: %s",
            processed_data.shape,
        )

        # Step 4: Generate missing-value report.
        analyzer = DataAnalyzer()

        missing_summary = analyzer.check_missing_values(
            processed_data,
        )

        missing_report_path = (
            ProjectPaths.REPORTS_DIR
            / "missing_values_summary.csv"
        )

        missing_summary.to_csv(
            missing_report_path,
            index=True,
        )

        logger.info(
            "Missing-value report saved: %s",
            missing_report_path,
        )

        # Step 5: Save merged dataset.
        output_path = (
            ProjectPaths.PROCESSED_DATA_DIR
            / "merged_data.parquet"
        )

        processed_data.to_parquet(
            output_path,
            index=False,
        )

        logger.info(
            "Processed dataset saved: %s",
            output_path,
        )

        logger.info(
            "Data pipeline completed successfully."
        )

    except Exception:
        logger.exception(
            "Data pipeline execution failed."
        )
        raise


if __name__ == "__main__":
    try:
        run_data_pipeline()
    except Exception:
        sys.exit(1)
