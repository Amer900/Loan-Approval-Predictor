"""
generate_eda_plots.py
----------------------
Generates all exploratory data analysis (EDA) visualizations for the
Loan Approval Predictor project and saves them as PNG files in
screenshots/. This script is called both standalone and mirrored inside
the notebooks/01_eda_and_modeling.ipynb notebook so the charts shown in
the notebook and the README stay in sync with one source of truth.
"""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for headless script execution

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

sns.set_style("whitegrid")
PALETTE = "viridis"

DATA_PATH = "data/processed/loan_data_cleaned.csv"
OUTPUT_DIR = "screenshots"


def plot_target_balance(df: pd.DataFrame, out_dir: str) -> None:
    """Bar chart showing the class balance of the target variable (Loan_Status)."""
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(x="Loan_Status", data=df, hue="Loan_Status",
                        palette=PALETTE, legend=False)
    ax.set_title("Loan Approval Status — Class Balance")
    ax.set_xlabel("Loan Status (Y = Approved, N = Rejected)")
    ax.set_ylabel("Count")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "target_class_balance.png"), dpi=150)
    plt.close()


def plot_numeric_distributions(df: pd.DataFrame, out_dir: str) -> None:
    """Histograms of the key continuous numeric features."""
    numeric_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, col in zip(axes, numeric_cols):
        sns.histplot(df[col], kde=True, ax=ax, color="teal")
        ax.set_title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "numeric_distributions.png"), dpi=150)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: str) -> None:
    """Correlation heatmap across numeric features (target encoded as 0/1)."""
    df_corr = df.copy()
    df_corr["Loan_Status_Binary"] = df_corr["Loan_Status"].map({"Y": 1, "N": 0})
    numeric_df = df_corr.select_dtypes(include=["int64", "float64"])

    plt.figure(figsize=(8, 6))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Correlation Heatmap — Numeric Features")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"), dpi=150)
    plt.close()


def plot_approval_by_categorical(df: pd.DataFrame, out_dir: str) -> None:
    """Grid of approval-rate bar charts across key categorical features."""
    cat_cols = ["Credit_History", "Education", "Property_Area", "Married"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_cols):
        approval_rate = (
            df.groupby(col)["Loan_Status"]
            .apply(lambda x: (x == "Y").mean())
            .sort_values(ascending=False)
        )
        sns.barplot(x=approval_rate.index.astype(str), y=approval_rate.values,
                    hue=approval_rate.index.astype(str), palette=PALETTE,
                    legend=False, ax=ax)
        ax.set_title(f"Approval Rate by {col}")
        ax.set_ylabel("Approval Rate")
        ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "approval_rate_by_category.png"), dpi=150)
    plt.close()


def plot_income_vs_status(df: pd.DataFrame, out_dir: str) -> None:
    """Boxplots comparing applicant income distribution against loan outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(x="Loan_Status", y="ApplicantIncome", data=df,
                hue="Loan_Status", palette=PALETTE, legend=False, ax=axes[0])
    axes[0].set_title("Applicant Income vs. Loan Status")

    sns.boxplot(x="Loan_Status", y="LoanAmount", data=df,
                hue="Loan_Status", palette=PALETTE, legend=False, ax=axes[1])
    axes[1].set_title("Loan Amount vs. Loan Status")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "income_and_amount_vs_status.png"), dpi=150)
    plt.close()


def run_eda(data_path: str = DATA_PATH, output_dir: str = OUTPUT_DIR) -> None:
    """Run the full EDA visualization suite and save all charts to disk."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)

    plot_target_balance(df, output_dir)
    plot_numeric_distributions(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    plot_approval_by_categorical(df, output_dir)
    plot_income_vs_status(df, output_dir)

    print(f"[run_eda] Saved 5 EDA charts to '{output_dir}/'")


if __name__ == "__main__":
    run_eda()
