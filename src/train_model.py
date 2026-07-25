"""
train_model.py
----------------
Trains multiple baseline classifiers on the preprocessed loan data,
evaluates each on the held-out test set, and produces a comparison
table + visualizations to identify the strongest candidate model
before hyperparameter tuning (see tune_model.py).

Algorithms compared:
    - Logistic Regression : interpretable linear baseline
    - Decision Tree        : captures non-linear splits, easy to explain
    - Random Forest        : ensemble, typically strong & less prone to
                              overfitting than a single tree
    - K-Nearest Neighbors  : distance-based, a useful contrast to the
                              linear/tree-based models above
"""

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from data_preprocessing import load_data, clean_data
from feature_engineering import run_feature_engineering_pipeline
from evaluate import (
    compute_metrics, plot_confusion_matrix, plot_model_comparison,
    save_comparison_table
)

RAW_DATA_PATH = "data/raw/loan_data.csv"
OUTPUT_DIR = "outputs"


def get_models() -> dict:
    """
    Instantiate the four baseline models with fixed random_state where
    applicable, for reproducibility.

    Returns:
        Dict mapping model name -> unfitted scikit-learn estimator.
    """
    return {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(),
    }


def train_and_evaluate_models(models: dict, X_train, y_train, X_test, y_test,
                               output_dir: str = OUTPUT_DIR):
    """
    Fit each model, evaluate it on the test set, and save a confusion
    matrix plot per model.

    Args:
        models: Dict of model name -> unfitted estimator.
        X_train, y_train: Training data.
        X_test, y_test: Test data.
        output_dir: Directory to save confusion matrix plots.

    Returns:
        Tuple of (fitted_models dict, results dict of metrics per model).
    """
    fitted_models = {}
    results = {}

    for name, model in models.items():
        print(f"[train_and_evaluate_models] Training {name}...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        # Not every estimator needs predict_proba here, but all four of ours
        # support it, which lets us compute ROC-AUC consistently.
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        results[name] = metrics
        fitted_models[name] = model

        safe_name = name.lower().replace(" ", "_")
        plot_confusion_matrix(
            y_test, y_pred, name,
            save_path=f"{output_dir}/confusion_matrix_{safe_name}.png"
        )

        print(f"  -> Accuracy: {metrics['accuracy']:.3f} | "
              f"F1: {metrics['f1_score']:.3f} | "
              f"ROC-AUC: {metrics['roc_auc']:.3f}")

    return fitted_models, results


def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    Convert the per-model metrics dict into a sorted comparison DataFrame.

    Sorted by F1-score (descending) rather than accuracy, since F1
    balances precision and recall and is more informative on our
    moderately imbalanced target (~69/31).

    Args:
        results: Dict of model name -> metrics dict.

    Returns:
        DataFrame indexed by model name, sorted by F1-score descending.
    """
    df = pd.DataFrame(results).T
    df = df.sort_values(by="f1_score", ascending=False)
    return df


def select_best_model(fitted_models: dict, comparison_df: pd.DataFrame):
    """
    Select the best-performing model based on F1-score.

    Args:
        fitted_models: Dict of model name -> fitted estimator.
        comparison_df: Comparison DataFrame sorted by F1-score descending.

    Returns:
        Tuple of (best_model_name, best_fitted_model).
    """
    best_model_name = comparison_df.index[0]
    best_model = fitted_models[best_model_name]
    print(f"[select_best_model] Best model by F1-score: {best_model_name} "
          f"(F1 = {comparison_df.loc[best_model_name, 'f1_score']:.3f})")
    return best_model_name, best_model


def run_training_pipeline():
    """
    Run the full baseline training + comparison pipeline end-to-end.

    Returns:
        Dict containing fitted_models, comparison_df, best_model_name,
        best_model, and the train/test data splits (needed downstream
        for hyperparameter tuning).
    """
    # Load and prepare data
    raw_df = load_data(RAW_DATA_PATH)
    cleaned_df = clean_data(raw_df)
    fe_result = run_feature_engineering_pipeline(cleaned_df)

    X_train, X_test = fe_result["X_train"], fe_result["X_test"]
    y_train, y_test = fe_result["y_train"], fe_result["y_test"]

    # Train and evaluate all baseline models
    models = get_models()
    fitted_models, results = train_and_evaluate_models(
        models, X_train, y_train, X_test, y_test
    )

    # Build comparison table + visual comparison + save both
    comparison_df = build_comparison_table(results)
    print("\n=== Model Comparison (sorted by F1-score) ===")
    print(comparison_df.round(3))

    save_comparison_table(comparison_df, f"{OUTPUT_DIR}/model_comparison.csv")
    plot_model_comparison(comparison_df, f"{OUTPUT_DIR}/model_comparison_chart.png")

    # Select the best baseline model
    best_model_name, best_model = select_best_model(fitted_models, comparison_df)

    return {
        "fitted_models": fitted_models,
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "scaler": fe_result["scaler"],
        "feature_names": fe_result["feature_names"],
    }


if __name__ == "__main__":
    # Allows this script to be run standalone: `python src/train_model.py`
    run_training_pipeline()
