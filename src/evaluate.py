"""
evaluate.py
------------
Reusable evaluation utilities shared across model training and
hyperparameter tuning: metric computation, confusion matrix plots,
and a multi-model comparison bar chart.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """
    Compute a standard set of classification metrics.

    Accuracy alone is included for completeness, but precision, recall,
    F1, and ROC-AUC are weighted more heavily in model selection since
    the target classes are moderately imbalanced (~69/31) — a model that
    just predicts the majority class would score high on accuracy alone
    while being practically useless.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        y_proba: Predicted probabilities for the positive class (optional,
            required for ROC-AUC).

    Returns:
        Dict of metric name -> value.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: str) -> None:
    """
    Plot and save a confusion matrix heatmap for a single model.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        model_name: Name of the model (used in the plot title).
        save_path: File path to save the PNG.
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected (0)", "Approved (1)"],
                yticklabels=["Rejected (0)", "Approved (1)"])
    plt.title(f"Confusion Matrix — {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_model_comparison(comparison_df: pd.DataFrame, save_path: str) -> None:
    """
    Plot a grouped bar chart comparing all models across all metrics.

    Args:
        comparison_df: DataFrame indexed by model name, columns = metrics.
        save_path: File path to save the PNG.
    """
    plot_df = comparison_df.reset_index().melt(
        id_vars="index", var_name="Metric", value_name="Score"
    ).rename(columns={"index": "Model"})

    plt.figure(figsize=(11, 6))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette="viridis")
    plt.title("Model Comparison Across Evaluation Metrics")
    plt.ylim(0, 1)
    plt.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_comparison_table(comparison_df: pd.DataFrame, save_path: str) -> None:
    """
    Save the model comparison table to CSV.

    Args:
        comparison_df: DataFrame indexed by model name, columns = metrics.
        save_path: File path to save the CSV.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    comparison_df.to_csv(save_path)
    print(f"[save_comparison_table] Saved comparison table to {save_path}")
