"""
predict.py
-----------
Inference helper used by app.py (Streamlit). Takes raw applicant input
(matching the original dataset's column names/values) and runs it
through the exact same feature engineering, encoding, and scaling
steps used during training, then produces a prediction with a
confidence score from the saved model.

Keeping this logic in src/ (rather than inline in app.py) means the
same prediction function could also be reused by a future CLI, batch
scoring script, or API endpoint without duplicating code.
"""

import joblib
import pandas as pd

from feature_engineering import engineer_features, encode_categorical_features

MODELS_DIR = "models"


def load_artifacts(models_dir: str = MODELS_DIR):
    """
    Load the trained model, fitted scaler, and expected feature name
    order from disk.

    Args:
        models_dir: Directory containing the saved joblib artifacts.

    Returns:
        Tuple of (model, scaler, feature_names).
    """
    model = joblib.load(f"{models_dir}/best_model.pkl")
    scaler = joblib.load(f"{models_dir}/scaler.pkl")
    feature_names = joblib.load(f"{models_dir}/feature_names.pkl")
    return model, scaler, feature_names


def build_raw_dataframe(applicant_input: dict) -> pd.DataFrame:
    """
    Convert a single applicant's raw form input into a one-row DataFrame
    matching the original dataset's column structure.

    Args:
        applicant_input: Dict with keys matching raw dataset columns:
            Gender, Married, Dependents, Education, Self_Employed,
            ApplicantIncome, CoapplicantIncome, LoanAmount,
            Loan_Amount_Term, Credit_History, Property_Area.

    Returns:
        One-row DataFrame ready for engineer_features().
    """
    return pd.DataFrame([applicant_input])


def preprocess_for_inference(applicant_input: dict, scaler, feature_names: list) -> pd.DataFrame:
    """
    Run a single applicant's raw input through the same engineer ->
    encode -> scale steps used during training, and align the result
    to the exact feature column order the model was trained on.

    Aligning to feature_names (via reindex) matters because a single
    prediction row might not naturally produce every one-hot column
    that appeared during training (e.g., if the applicant's
    Property_Area is "Rural", no Property_Area_* dummy column gets
    created for that row at all, since Rural was the dropped baseline
    category) — reindexing fills any such missing columns with 0,
    which is the mathematically correct value for a one-hot encoding.

    Args:
        applicant_input: Dict of raw applicant field values.
        scaler: Fitted StandardScaler from training.
        feature_names: Ordered list of feature columns the model expects.

    Returns:
        A one-row, scaled DataFrame ready for model.predict().
    """
    df = build_raw_dataframe(applicant_input)
    df = engineer_features(df)
    df = encode_categorical_features(df)

    # Ensure every expected column exists (fills any missing one-hot
    # columns with 0) and that columns are in the exact training order.
    df = df.reindex(columns=feature_names, fill_value=0)

    scaled_array = scaler.transform(df)
    return pd.DataFrame(scaled_array, columns=feature_names)


def predict_loan_status(applicant_input: dict, model=None, scaler=None,
                         feature_names=None) -> dict:
    """
    Predict loan approval status for a single applicant, with a
    confidence score.

    Args:
        applicant_input: Dict of raw applicant field values.
        model, scaler, feature_names: Optionally pass already-loaded
            artifacts (e.g., cached in a Streamlit session) to avoid
            reloading from disk on every prediction. If any are None,
            they are loaded fresh via load_artifacts().

    Returns:
        Dict with:
            - prediction: "Approved" or "Rejected"
            - confidence: probability of the predicted class (0-1)
            - approval_probability: raw probability of the "Approved" class
    """
    if model is None or scaler is None or feature_names is None:
        model, scaler, feature_names = load_artifacts()

    X = preprocess_for_inference(applicant_input, scaler, feature_names)

    predicted_class = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]  # [P(class=0), P(class=1)]

    approval_probability = probabilities[1]
    confidence = probabilities[predicted_class]

    return {
        "prediction": "Approved" if predicted_class == 1 else "Rejected",
        "confidence": float(confidence),
        "approval_probability": float(approval_probability),
    }


if __name__ == "__main__":
    # Quick manual smoke test: a strong applicant (good credit history,
    # married, graduate) vs. a weak one (no credit history).
    strong_applicant = {
        "Gender": "Male", "Married": "Yes", "Dependents": "0",
        "Education": "Graduate", "Self_Employed": "No",
        "ApplicantIncome": 6000, "CoapplicantIncome": 2000,
        "LoanAmount": 120, "Loan_Amount_Term": 360,
        "Credit_History": 1, "Property_Area": "Semiurban",
    }
    weak_applicant = {
        "Gender": "Female", "Married": "No", "Dependents": "2",
        "Education": "Not Graduate", "Self_Employed": "Yes",
        "ApplicantIncome": 2500, "CoapplicantIncome": 0,
        "LoanAmount": 150, "Loan_Amount_Term": 360,
        "Credit_History": 0, "Property_Area": "Rural",
    }

    print("Strong applicant:", predict_loan_status(strong_applicant))
    print("Weak applicant:", predict_loan_status(weak_applicant))
