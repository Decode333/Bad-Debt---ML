import logging
from src.data.load_data import read_data_files

LOGGER = logging.getLogger(__name__)

data_sources = {"Data":"src/resources/data/raw/Data.xlsm","Additional_Info":"src/resources/data/raw/Additional_Info.xlsx"}

def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

def main():
    configure_logging()

    LOGGER.info("Reading the raw data...")

    debt_data = read_data_files(data_sources)




if __name__ == "__main__":
    raise SystemExit(main())