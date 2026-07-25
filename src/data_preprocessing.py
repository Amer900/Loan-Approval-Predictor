"""
data_preprocessing.py
----------------------
Handles loading the raw loan dataset and cleaning it:
    - dropping non-predictive identifier columns
    - imputing missing values (strategy chosen per column type)
    - removing duplicate rows
    - saving a cleaned version to data/processed/

This module is imported by both the EDA notebook and the training
pipeline so that cleaning logic lives in exactly one place.
"""

import pandas as pd
import os

# ---------------------------------------------------------------------------
# Column groupings used across this module.
# Keeping these as constants avoids "magic strings" scattered through the
# code and makes it obvious at a glance which columns are treated how.
# ---------------------------------------------------------------------------
CATEGORICAL_MODE_IMPUTE_COLS = [
    "Gender", "Married", "Dependents", "Self_Employed", "Credit_History"
]
NUMERIC_MEDIAN_IMPUTE_COLS = ["LoanAmount"]
LOAN_TERM_COL = "Loan_Amount_Term"
ID_COL = "Loan_ID"
TARGET_COL = "Loan_Status"


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw loan dataset from a CSV file.

    Args:
        filepath: Path to the raw CSV file.

    Returns:
        A pandas DataFrame containing the raw data.
    """
    df = pd.read_csv(filepath)
    print(f"[load_data] Loaded {df.shape[0]} rows and {df.shape[1]} columns from {filepath}")
    return df


def drop_identifier_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop the Loan_ID column.

    Loan_ID is a unique identifier with no predictive value — keeping it
    in the feature set would let a model "memorize" rows instead of
    learning generalizable patterns, and it would also break encoding
    (614 unique categorical values).

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame without the identifier column.
    """
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
        print(f"[drop_identifier_column] Dropped '{ID_COL}' column")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values using a strategy appropriate to each column's type.

    Strategy rationale:
        - Categorical columns (Gender, Married, Dependents, Self_Employed)
          and Credit_History (effectively a binary flag: 1 = good history,
          0 = bad history) are imputed with the MODE (most frequent value).
          Mode imputation is standard for categorical data since mean/median
          are undefined for non-numeric categories, and it avoids introducing
          new categories or biasing the distribution.
        - LoanAmount (continuous, right-skewed with a few large outliers) is
          imputed with the MEDIAN rather than the mean, since the median is
          robust to outliers and skew.
        - Loan_Amount_Term is imputed with the MODE because it is a discrete
          value that overwhelmingly takes on one value (360 months / 30-year
          term) in this dataset, so the mode is the most representative fill.

    Args:
        df: Input DataFrame (post identifier removal).

    Returns:
        DataFrame with missing values filled.
    """
    df = df.copy()

    missing_before = df.isnull().sum().sum()

    # Categorical / discrete columns -> fill with mode
    for col in CATEGORICAL_MODE_IMPUTE_COLS:
        if col in df.columns and df[col].isnull().any():
            mode_value = df[col].mode()[0]
            df[col] = df[col].fillna(mode_value)
            print(f"[handle_missing_values] Filled '{col}' missing values with mode: {mode_value}")

    # Loan_Amount_Term -> fill with mode (dominant single value in this data)
    if LOAN_TERM_COL in df.columns and df[LOAN_TERM_COL].isnull().any():
        mode_term = df[LOAN_TERM_COL].mode()[0]
        df[LOAN_TERM_COL] = df[LOAN_TERM_COL].fillna(mode_term)
        print(f"[handle_missing_values] Filled '{LOAN_TERM_COL}' missing values with mode: {mode_term}")

    # Continuous columns -> fill with median (robust to skew/outliers)
    for col in NUMERIC_MEDIAN_IMPUTE_COLS:
        if col in df.columns and df[col].isnull().any():
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
            print(f"[handle_missing_values] Filled '{col}' missing values with median: {median_value}")

    missing_after = df.isnull().sum().sum()
    print(f"[handle_missing_values] Total missing values: {missing_before} -> {missing_after}")

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows from the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with duplicate rows removed.
    """
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"[remove_duplicates] Removed {before - after} duplicate row(s)")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full cleaning pipeline: drop identifier, impute missing
    values, and remove duplicates.

    Args:
        df: Raw input DataFrame.

    Returns:
        Cleaned DataFrame ready for EDA / feature engineering.
    """
    df = drop_identifier_column(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    return df


def save_processed_data(df: pd.DataFrame, filepath: str) -> None:
    """
    Save the cleaned DataFrame to disk, creating the destination
    directory if it doesn't already exist.

    Args:
        df: Cleaned DataFrame to save.
        filepath: Destination path for the processed CSV.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"[save_processed_data] Saved cleaned data to {filepath} ({df.shape[0]} rows)")


if __name__ == "__main__":
    # Allows this script to be run standalone: `python src/data_preprocessing.py`
    RAW_PATH = "data/raw/loan_data.csv"
    PROCESSED_PATH = "data/processed/loan_data_cleaned.csv"

    raw_df = load_data(RAW_PATH)
    cleaned_df = clean_data(raw_df)
    save_processed_data(cleaned_df, PROCESSED_PATH)
