"""
feature_engineering.py
------------------------
Transforms the cleaned dataset into a model-ready numeric format:
    - engineered features (combined income, log transforms for skew)
    - categorical encoding (binary label encoding + one-hot for
      multi-category features)
    - target encoding (Y/N -> 1/0)
    - train/test split
    - feature scaling (fit on train only, to avoid data leakage)

This module is used by both the notebook and src/train_model.py so
preprocessing logic lives in exactly one place.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COL = "Loan_Status"

# Binary categorical columns -> simple 0/1 label encoding
BINARY_MAP_COLS = {
    "Gender": {"Male": 1, "Female": 0},
    "Married": {"Yes": 1, "No": 0},
    "Education": {"Graduate": 1, "Not Graduate": 0},
    "Self_Employed": {"Yes": 1, "No": 0},
}

# Multi-category column -> one-hot encoded
ONE_HOT_COLS = ["Property_Area"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features and reduce skew in existing ones.

    Decisions:
        - TotalIncome = ApplicantIncome + CoapplicantIncome. A coapplicant's
          income directly affects loan affordability, so combining them into
          a single "household income" signal is more meaningful to a model
          than treating them as two separate, partially redundant columns
          (EDA showed LoanAmount correlates with ApplicantIncome at 0.57,
          suggesting these income figures carry overlapping information).
          The original two columns are dropped after combining to avoid
          redundancy.
        - Log-transform TotalIncome and LoanAmount (np.log1p, which handles
          zero values safely). EDA showed both are strongly right-skewed
          with high-end outliers; log-transforming compresses that skew,
          which particularly helps scale-sensitive / distance-based models
          like Logistic Regression and KNN.
        - Dependents contains the string "3+" — converted to numeric 3 so
          the column can be used as a numeric feature (still meaningfully
          ordinal: 0 < 1 < 2 < 3+).

    Args:
        df: Cleaned DataFrame (post data_preprocessing.clean_data).

    Returns:
        DataFrame with engineered features.
    """
    df = df.copy()

    # Combine applicant + coapplicant income into one household income signal
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df = df.drop(columns=["ApplicantIncome", "CoapplicantIncome"])

    # Reduce right-skew on income and loan amount via log1p transform
    df["TotalIncome_Log"] = np.log1p(df["TotalIncome"])
    df["LoanAmount_Log"] = np.log1p(df["LoanAmount"])
    df = df.drop(columns=["TotalIncome", "LoanAmount"])

    # Convert "3+" to numeric 3 so Dependents can be treated as a number
    df["Dependents"] = df["Dependents"].replace("3+", 3).astype(int)

    print("[engineer_features] Created TotalIncome_Log, LoanAmount_Log; "
          "converted Dependents to numeric")
    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical FEATURE columns into numeric form (does not touch
    the target column). Split out from encode_features() so this same
    logic can be reused at inference time in src/predict.py, where there
    is no target column to encode.

    Decisions:
        - Binary categoricals (Gender, Married, Education, Self_Employed)
          use direct 0/1 mapping rather than one-hot encoding, since a
          binary category one-hot-encodes to a single redundant column
          anyway — direct mapping is simpler and equally valid.
        - Property_Area (3 unordered categories: Urban/Semiurban/Rural)
          uses one-hot encoding with drop_first=True to avoid the dummy
          variable trap (perfect multicollinearity), since there's no
          natural ordinal relationship between these categories.
        - Credit_History is already numeric (0/1) in the source data, so
          no transformation is needed there.

    Args:
        df: DataFrame after engineer_features().

    Returns:
        DataFrame with all feature columns numeric.
    """
    df = df.copy()

    # Binary categorical -> 0/1
    for col, mapping in BINARY_MAP_COLS.items():
        df[col] = df[col].map(mapping)

    # Multi-category -> one-hot (drop_first avoids multicollinearity)
    df = pd.get_dummies(df, columns=ONE_HOT_COLS, drop_first=True)

    # One-hot output is boolean in modern pandas; cast to int for consistency
    one_hot_generated_cols = [c for c in df.columns if c.startswith("Property_Area_")]
    df[one_hot_generated_cols] = df[one_hot_generated_cols].astype(int)

    print(f"[encode_categorical_features] Encoded binary columns "
          f"{list(BINARY_MAP_COLS.keys())}, one-hot encoded {ONE_HOT_COLS}")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical columns AND the target column into numeric form.
    Used during training, where a target column is present.

    Args:
        df: DataFrame after engineer_features(), including target column.

    Returns:
        Fully numeric DataFrame ready for scaling/splitting.
    """
    df = encode_categorical_features(df)
    df[TARGET_COL] = df[TARGET_COL].map({"Y": 1, "N": 0})
    print("[encode_features] Mapped target to 0/1")
    return df


def split_features_target(df: pd.DataFrame):
    """
    Split the encoded DataFrame into feature matrix X and target vector y.

    Args:
        df: Fully encoded DataFrame.

    Returns:
        Tuple of (X, y).
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def train_test_split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2,
                           random_state: int = 42):
    """
    Split features/target into train and test sets.

    Uses stratify=y to preserve the ~69/31 class ratio in both splits,
    which matters given the class imbalance identified during EDA.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Fraction of data to hold out for testing.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[train_test_split_data] Train: {X_train.shape[0]} rows | "
          f"Test: {X_test.shape[0]} rows (stratified on target)")
    return X_train, X_test, y_train, y_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Scale numeric features using StandardScaler.

    Critically, the scaler is FIT ONLY on X_train and then used to
    TRANSFORM both X_train and X_test. Fitting on the full dataset
    (including test data) would leak information about the test set's
    distribution into training — a common and subtle data leakage bug.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, fitted_scaler) where the
        scaled outputs are DataFrames with original column names preserved.
    """
    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    print("[scale_features] Fit StandardScaler on training data only; "
          "applied to both train and test sets")
    return X_train_scaled, X_test_scaled, scaler


def run_feature_engineering_pipeline(df: pd.DataFrame, test_size: float = 0.2,
                                      random_state: int = 42):
    """
    Run the complete feature engineering pipeline end-to-end:
    engineer -> encode -> split X/y -> train/test split -> scale.

    Args:
        df: Cleaned DataFrame (output of data_preprocessing.clean_data).
        test_size: Fraction of data held out for testing.
        random_state: Seed for reproducibility.

    Returns:
        Dict containing X_train_scaled, X_test_scaled, y_train, y_test,
        and the fitted scaler (needed later for scaling new prediction
        inputs in the Streamlit app).
    """
    df = engineer_features(df)
    df = encode_features(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size, random_state)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": list(X.columns),
    }


if __name__ == "__main__":
    # Allows this script to be run standalone: `python src/feature_engineering.py`
    cleaned_df = pd.read_csv("data/processed/loan_data_cleaned.csv")
    result = run_feature_engineering_pipeline(cleaned_df)
    print("\nFinal feature columns:", result["feature_names"])
    print("X_train shape:", result["X_train"].shape)
    print("X_test shape:", result["X_test"].shape)
