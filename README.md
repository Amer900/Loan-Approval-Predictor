Intern ID - CITS5682

# 🏦 Loan Approval Predictor

An end-to-end machine learning project that predicts whether a loan application will be **approved or rejected** based on applicant financial and demographic data — built to demonstrate a complete, production-style ML workflow from raw data to a deployed prediction interface.

![Model Comparison](outputs/model_comparison_chart.png)

---

## 📋 Project Overview

The Loan Approval Predictor is a supervised binary classification project that automates the initial screening decision financial institutions make on loan applications. It walks through the full ML lifecycle: data cleaning, exploratory analysis, feature engineering, training and comparing four different algorithms, hyperparameter tuning, and deploying the final model behind an interactive Streamlit app that returns a prediction with a confidence score.

The project is organized as clean, modular, well-commented Python — each pipeline stage (cleaning, EDA, feature engineering, training, tuning, inference) lives in its own file under `src/`, so any stage can be understood, tested, or reused independently.

## 🎯 Problem Statement

Manually assessing every loan application against dozens of financial and demographic variables is slow and inconsistent across reviewers. This project trains a binary classifier on historical loan application outcomes to predict `Loan_Status` (Approved / Rejected), automating the first-pass screening decision and surfacing which applicant factors most influence approval.

## 📊 Dataset Information

- **Source**: The classic "Loan Prediction" dataset (614 rows, 13 columns), widely used for introductory classification tasks.
- **Target variable**: `Loan_Status` (`Y` = Approved, `N` = Rejected)
- **Features**:

  | Feature | Description |
  |---|---|
  | `Gender` | Applicant gender |
  | `Married` | Marital status |
  | `Dependents` | Number of dependents (0, 1, 2, 3+) |
  | `Education` | Graduate / Not Graduate |
  | `Self_Employed` | Self-employment status |
  | `ApplicantIncome` | Applicant's monthly income |
  | `CoapplicantIncome` | Coapplicant's monthly income |
  | `LoanAmount` | Requested loan amount (in thousands) |
  | `Loan_Amount_Term` | Loan repayment term, in days |
  | `Credit_History` | Whether credit history meets guidelines (1/0) |
  | `Property_Area` | Urban / Semiurban / Rural |

- **Class balance**: ~69% Approved vs. 31% Rejected (moderately imbalanced — see [Results](#-results) for how this shaped model evaluation).

## 🛠️ Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data handling | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Machine learning | scikit-learn |
| Model persistence | joblib |
| Web app | Streamlit |
| Notebooks | Jupyter |

## 🤖 ML Algorithms Used

Four classifiers were trained and compared:

| Algorithm | Why it was included |
|---|---|
| **Logistic Regression** | Interpretable linear baseline; well-suited when one feature (here, `Credit_History`) is strongly predictive |
| **Decision Tree** | Captures non-linear splits; easy to explain, but prone to overfitting unpruned |
| **Random Forest** | Ensemble of trees; typically more robust and less overfit than a single tree |
| **K-Nearest Neighbors** | Distance-based approach; a useful contrast to the linear/tree-based models |

**Winner: Logistic Regression**, selected by F1-score (see [Results](#-results)) and then tuned via `GridSearchCV`.

## ⚙️ Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd loan-approval-predictor

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## ▶️ Usage

**Run the full pipeline from scratch** (cleans data, trains all models, tunes the best one, saves final artifacts):

```bash
python src/data_preprocessing.py      # Clean raw data -> data/processed/
python src/generate_eda_plots.py      # Generate EDA charts -> screenshots/
python src/train_model.py             # Train & compare 4 models -> outputs/
python src/tune_model.py              # Tune best model, save final model -> models/
```

**Explore the analysis interactively**:

```bash
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

**Launch the prediction app**:

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (typically `http://localhost:8501`) in your browser, fill in the applicant details form, and click **Predict Loan Approval** to see the result and confidence score.

## 📈 Results

All four models were evaluated on a held-out, stratified 20% test set (123 rows). Because the target is moderately imbalanced (~69/31), models were ranked by **F1-score** rather than accuracy alone.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.854** | 0.832 | 0.988 | **0.903** | **0.855** |
| Random Forest | 0.837 | 0.857 | 0.918 | 0.886 | 0.835 |
| K-Nearest Neighbors | 0.829 | 0.827 | 0.953 | 0.885 | 0.746 |
| Decision Tree | 0.715 | 0.812 | 0.765 | 0.788 | 0.685 |

**After `GridSearchCV` tuning** (best params: `C=0.01, solver='lbfgs'`, 5-fold CV, scored on F1):

| | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Baseline | 0.854 | 0.832 | 0.988 | 0.903 | 0.855 |
| Tuned | 0.854 | 0.832 | 0.988 | 0.903 | 0.846 |

Tuning matched the baseline's F1 without improving it further — on a dataset this size (491 training rows), the untuned default was already close to optimal. This is reported honestly rather than overstated; the tuned model was kept only because it didn't regress on F1.

**Key insight**: `Credit_History` is by far the strongest predictor of loan approval — applicants with a qualifying credit history are approved at a dramatically higher rate than those without one (see `screenshots/approval_rate_by_category.png`). `ApplicantIncome` and `LoanAmount`, by contrast, showed little standalone separation between approved and rejected applications.

**Confusion matrix (final model)**:

![Confusion Matrix - Logistic Regression](outputs/confusion_matrix_tuned_model.png)

## 📁 Folder Structure

```
loan-approval-predictor/
├── data/
│   ├── raw/                          # Original, untouched dataset
│   │   └── loan_data.csv
│   └── processed/                    # Cleaned dataset
│       └── loan_data_cleaned.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb     # Full narrative EDA walkthrough
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py         # Load, clean, impute, deduplicate
│   ├── generate_eda_plots.py         # EDA visualizations
│   ├── feature_engineering.py        # Feature creation, encoding, scaling
│   ├── evaluate.py                   # Metrics & evaluation plots
│   ├── train_model.py                # Train & compare 4 baseline models
│   ├── tune_model.py                 # GridSearchCV tuning + save final model
│   └── predict.py                    # Inference helper used by app.py
├── models/
│   ├── best_model.pkl                # Final trained model
│   ├── scaler.pkl                    # Fitted StandardScaler
│   └── feature_names.pkl             # Expected feature column order
├── screenshots/                      # EDA charts + app UI preview
├── outputs/                          # Model comparison tables, confusion matrices
├── app.py                            # Streamlit prediction interface
├── requirements.txt
├── README.md
└── .gitignore
```

## 🔮 Future Improvements

- **Add more features**: employment tenure, existing debt-to-income ratio, or loan purpose could improve predictive power beyond what's available in this dataset.
- **Try gradient boosting models** (XGBoost, LightGBM) for a potential accuracy/F1 boost over the current linear/tree baselines.
- **SHAP-based explainability**: surface per-prediction feature contributions in the Streamlit app so users see *why* a specific application was approved or rejected, not just the outcome.
- **Handle class imbalance more explicitly**: experiment with class-weighting or SMOTE oversampling rather than relying solely on F1-score-based model selection.
- **Add input validation & guardrails** in the Streamlit app (e.g., flag unrealistic income/loan combinations before prediction).
- **Deploy publicly** (e.g., Streamlit Community Cloud) with a live demo link for easier recruiter access.
- **Add automated tests** (`pytest`) for the preprocessing and feature engineering functions to guard against silent pipeline regressions.

---

*This project was built as a portfolio piece to demonstrate an end-to-end applied machine learning workflow, from raw data through to a deployed, user-facing prediction tool.*
