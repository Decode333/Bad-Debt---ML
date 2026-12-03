import pandas as pd
import logging

LOGGER = logging.getLogger(__name__)


def read_data_files(files):
    files_data=dict()
    for file in files.keys():
        filepath = files[file]
        LOGGER.info(f"Read file: {file}")
        data = pd.read_excel(filepath, engine="openpyxl")
        LOGGER.info("SUCCESS")

        data.columns = data.columns.str.strip()
        validate_customer_col(data.columns,file)
        null_cus = data["Customer"].isna().sum()
        LOGGER.info(f"Missing Customer in {file}: {null_cus}")
        if null_cus > 0:
            data = data.loc[~data["Customer"].isna()]
            LOGGER.info(f"Dropped {null_cus} rows with null Customer Ids")
        LOGGER.info(f"Loaded {data.shape} data from {file}")
        files_data[file] = data

    return files_data

def validate_customer_col(data_cols,file):
    if "Customer" not in data_cols:
        raise KeyError(f"Customer column is not present in the file {file}")
    

