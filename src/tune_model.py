"""
tune_model.py
--------------
Takes the best-performing baseline model identified in train_model.py
(Logistic Regression) and tunes its hyperparameters using GridSearchCV
with cross-validation. Compares tuned vs. baseline performance, then
persists the final model, scaler, and feature name list to models/
using joblib — these three artifacts together are everything the
Streamlit app needs to make predictions on new, raw user input.
"""

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from train_model import run_training_pipeline
from evaluate import compute_metrics, plot_confusion_matrix

MODELS_DIR = "models"
OUTPUT_DIR = "outputs"

# Hyperparameter grids for each candidate model. GridSearchCV will only
# actually be run on whichever model was selected as best in train_model.py,
# but grids are defined for all four so this script generalizes if the
# best model changes (e.g., after adding new features or more data).
PARAM_GRIDS = {
    "Logistic Regression": {
        "model": LogisticRegression(random_state=42, max_iter=1000),
        "params": {
            # L2 (ridge) penalty is scikit-learn's default and is left
            # unset here — passing penalty="l2" explicitly is deprecated
            # in newer scikit-learn versions. We tune regularization
            # strength (C) and solver instead.
            "C": [0.01, 0.1, 1, 10, 100],
            "solver": ["lbfgs", "liblinear"],
        },
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5, 10],
        },
    },
    "K-Nearest Neighbors": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 9, 11, 15],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
    },
}


def tune_model(model_name: str, X_train, y_train, cv: int = 5):
    """
    Run GridSearchCV for the given model name over its predefined
    hyperparameter grid.

    Decisions:
        - Scoring is set to 'f1' (not accuracy) to stay consistent with
          how the best baseline model was selected in train_model.py,
          given the class imbalance identified during EDA.
        - cv=5 (5-fold cross-validation) balances reliable performance
          estimates against runtime — a good default for a dataset of
          this size (~491 training rows).

    Args:
        model_name: Key into PARAM_GRIDS.
        X_train, y_train: Training data.
        cv: Number of cross-validation folds.

    Returns:
        Fitted GridSearchCV object.
    """
    config = PARAM_GRIDS[model_name]
    print(f"[tune_model] Running GridSearchCV for {model_name} "
          f"({cv}-fold CV, scoring='f1')...")

    grid_search = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        scoring="f1",
        cv=cv,
        # This search is deliberately small (10 fits per CV fold).  Keeping
        # it single-process makes it reliable in restricted environments
        # where worker-process creation is unavailable (for example some
        # hosted IDEs and CI sandboxes).
        n_jobs=1,
    )
    grid_search.fit(X_train, y_train)

    print(f"[tune_model] Best params: {grid_search.best_params_}")
    print(f"[tune_model] Best CV F1-score: {grid_search.best_score_:.3f}")
    return grid_search


def compare_baseline_vs_tuned(baseline_metrics: dict, tuned_metrics: dict) -> pd.DataFrame:
    """
    Build a side-by-side comparison table of baseline vs. tuned performance.

    Args:
        baseline_metrics: Metrics dict for the untuned baseline model.
        tuned_metrics: Metrics dict for the tuned model.

    Returns:
        Comparison DataFrame.
    """
    df = pd.DataFrame({"Baseline": baseline_metrics, "Tuned": tuned_metrics}).T
    return df


def save_artifacts(model, scaler, feature_names: list, models_dir: str = MODELS_DIR):
    """
    Persist the final trained model, fitted scaler, and feature name
    list to disk using joblib.

    All three are needed at inference time: the scaler to transform raw
    user input the same way training data was scaled, feature_names to
    ensure input columns are ordered/named consistently, and the model
    itself to generate the prediction.

    Args:
        model: Final fitted model.
        scaler: Fitted StandardScaler from feature engineering.
        feature_names: Ordered list of feature column names.
        models_dir: Directory to save artifacts into.
    """
    joblib.dump(model, f"{models_dir}/best_model.pkl")
    joblib.dump(scaler, f"{models_dir}/scaler.pkl")
    joblib.dump(feature_names, f"{models_dir}/feature_names.pkl")
    print(f"[save_artifacts] Saved best_model.pkl, scaler.pkl, "
          f"feature_names.pkl to {models_dir}/")


def run_tuning_pipeline():
    """
    Run the full tuning pipeline end-to-end:
    train baselines -> tune the best one -> compare -> save final artifacts.
    """
    # Step 1: re-run baseline training to get the best model name + data splits
    baseline_result = run_training_pipeline()
    best_model_name = baseline_result["best_model_name"]
    X_train, X_test = baseline_result["X_train"], baseline_result["X_test"]
    y_train, y_test = baseline_result["y_train"], baseline_result["y_test"]

    baseline_model = baseline_result["fitted_models"][best_model_name]
    baseline_pred = baseline_model.predict(X_test)
    baseline_proba = baseline_model.predict_proba(X_test)[:, 1]
    baseline_metrics = compute_metrics(y_test, baseline_pred, baseline_proba)

    # Step 2: tune the best model via GridSearchCV
    grid_search = tune_model(best_model_name, X_train, y_train)
    tuned_model = grid_search.best_estimator_

    tuned_pred = tuned_model.predict(X_test)
    tuned_proba = tuned_model.predict_proba(X_test)[:, 1]
    tuned_metrics = compute_metrics(y_test, tuned_pred, tuned_proba)

    # Step 3: compare baseline vs tuned
    comparison_df = compare_baseline_vs_tuned(baseline_metrics, tuned_metrics)
    print(f"\n=== {best_model_name}: Baseline vs. Tuned ===")
    print(comparison_df.round(3))
    comparison_df.to_csv(f"{OUTPUT_DIR}/baseline_vs_tuned_comparison.csv")

    plot_confusion_matrix(
        y_test, tuned_pred, f"{best_model_name} (Tuned)",
        save_path=f"{OUTPUT_DIR}/confusion_matrix_tuned_model.png"
    )

    # Step 4: decide which to keep — tuned model unless it performs worse
    # (GridSearchCV optimizes CV F1 on training folds, so it's possible,
    # though uncommon, for the tuned model to slightly underperform the
    # baseline on this particular held-out test set; we guard against
    # blindly deploying a regression).
    if tuned_metrics["f1_score"] >= baseline_metrics["f1_score"]:
        final_model = tuned_model
        print(f"\n[run_tuning_pipeline] Tuned model improved/matched F1 "
              f"({tuned_metrics['f1_score']:.3f} >= {baseline_metrics['f1_score']:.3f}) "
              f"-> keeping tuned model")
    else:
        final_model = baseline_model
        print(f"\n[run_tuning_pipeline] Tuned model underperformed baseline on "
              f"test set ({tuned_metrics['f1_score']:.3f} < {baseline_metrics['f1_score']:.3f}) "
              f"-> keeping baseline model")

    # Step 5: persist final artifacts for the Streamlit app
    save_artifacts(
        final_model,
        baseline_result["scaler"],
        baseline_result["feature_names"],
    )

    return {
        "final_model": final_model,
        "best_model_name": best_model_name,
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": tuned_metrics,
        "comparison_df": comparison_df,
    }


if __name__ == "__main__":
    # Allows this script to be run standalone: `python src/tune_model.py`
    run_tuning_pipeline()
