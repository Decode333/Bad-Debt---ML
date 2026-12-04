import logging
import pandas as pd
from src.data import analyse_data
LOGGER = logging.getLogger(__name__)

def merge_data(data):
    merged_data = data["Data"]

    for name, df in data.items():
        if name == "Data":
            continue

        merged_data = pd.merge(
            merged_data,
            df,
            on="Customer",
            how="inner",
        )
        LOGGER.info(f"Merged the {name} to Data")
    LOGGER.info(f"Merged Dataset Shape: {merged_data.shape}")

    return merged_data

def removed_duplicate_customers(data):

    analyse_data.duplicate_check(data,"Customer")

    # Remove duplicate customers, keeping the first occurrence
    data = data.drop_duplicates(
        subset=["Customer"],
        keep="first"
    ).reset_index(drop=True)
    LOGGER.info(f"Dataset size after dropping duplicates: {data.shape}")

    return data

def drop_columns(data,cols):

    # dropping these two columns as there are more than 90% are missing values
    data.drop(cols,axis=1,inplace=True,errors="ignore")
    LOGGER.info(f"Dropped columns: {cols}")
    
    return data