import os
import logging
import pandas as pd
import matplotlib
# 1. Use a non-interactive backend so no GUI window pops up or blocks execution
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns



LOGGER = logging.getLogger(__name__)

def duplicate_check(data,col):
    duplicate_data = data[
        data.duplicated(
            subset=[col],
            keep=False
        )
    ].sort_values(col)

    duplicate_data_count = (
        duplicate_data[col].nunique()
    )

    duplicate_record_count = len(duplicate_data)

    LOGGER.info(f"Unique Duplicate {col}: {duplicate_data_count}")
    LOGGER.info(f"Total Records of Duplicate {col}: {duplicate_record_count}")

def check_missing_values(data):
    # Total missing values in each column
    missing_values = data.isnull().sum()

    # Missing value percentage
    missing_percentage = (
        data.isnull().sum() / len(data)
    ) * 100

    # Create missing value summary
    missing_summary = pd.DataFrame({
        'Missing_Count': missing_values,
        'Missing_Percentage': missing_percentage
    })

    # Sort by missing count (descending)
    missing_summary = missing_summary.sort_values(
        by='Missing_Count',
        ascending=False
    )

    # Display columns containing missing values
    missing_summary = missing_summary[
        missing_summary['Missing_Count'] > 0
    ]

    return missing_summary


# 2. Plotting Function
def make_barplot(data, x,y,title,title_suffix=""):
    
    if data.empty:
        return None

    fig, ax = plt.subplots(figsize=(14, 6))

    sns.barplot(
        data=data,
        x=x,
        y=y,
        ax=ax
    )

    title = title
    if title_suffix:
        title = f"{title} ({title_suffix})"

    ax.tick_params(axis='x', rotation=90)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)

    fig.tight_layout()
    return fig


def save_and_close_fig(fig, filename, output_dir="src/resources/plots", dpi=150):

    if fig is None:
        LOGGER.info(f"[{filename}] No missing values to plot. Skipping save.")
        return

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{filename}.png")

    fig.savefig(filepath, bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    LOGGER.info(f"Saved plot: {filepath}")