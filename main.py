import logging
from src.data.load_data import read_data_files
from src.data import process_data, analyse_data

LOGGER = logging.getLogger(__name__)

data_sources = {"Data":"src/resources/data/raw/Data.xlsm","Additional_Info":"src/resources/data/raw/Additional_Info.xlsx"}
drop_columns = ["AGENCY_AMT","MTH_TILL_AGENCY","NO_MONTHS_VCR228","NO_SUM_VCR053","NO_MONTHS_VCR258"]

def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

def main():
    configure_logging()

    LOGGER.info("Starting to read the raw data...")
    debt_data = read_data_files(data_sources)
    
    LOGGER.info("Begin to merge data...")
    merged_data = process_data.merge_data(debt_data)
    LOGGER.info("Data merge completed!!!")

    merged_data = process_data.removed_duplicate_customers(merged_data)

    LOGGER.info("Starting EDA...")
    missing_info = analyse_data.check_missing_values(merged_data)
    LOGGER.info(f"Missing data analysis summary: \n{missing_info}")

    plot_df = missing_info.reset_index()    
    beforePlot = analyse_data.make_barplot(plot_df,x=plot_df.columns[0],y='Missing_Percentage',
                                           title='Missing Values % by Column',title_suffix="Before dropping")
    analyse_data.save_and_close_fig(beforePlot, filename="01_missing_before_cleaning")

    merged_data = process_data.drop_columns(merged_data,drop_columns)

    missing_info = analyse_data.check_missing_values(merged_data)   
    LOGGER.info(f"Missing data analysis summary after dropping columns: \n{missing_info}")

    plot_df = missing_info.reset_index()    
    afterPlot = analyse_data.make_barplot(plot_df,x=plot_df.columns[0],y='Missing_Percentage',
                                           title='Missing Values % by Column',title_suffix="After dropping")
    analyse_data.save_and_close_fig(afterPlot, filename="02_missing_after_dropping")




if __name__ == "__main__":
    raise SystemExit(main())