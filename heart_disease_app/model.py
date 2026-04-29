"""
model.py
────────
Handles:
  • Training Logistic Regression (baseline) + Random Forest + SVM
  • Evaluation (accuracy, confusion matrix, classification report)
  • Feature-importance extraction
  • Model save / load with joblib

Built-in / standard-library functions highlighted with  # <<BUILTIN>>
"""

import os
import pickle
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# sklearn estimators & metrics ── all <<BUILTIN>> sklearn
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.svm           import SVC
from sklearn.metrics       import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
import joblib                                     # <<BUILTIN>> model serialisation

# ── Model registry ────────────────────────────────────────────────────────────
def get_models() -> Dict:
    """
    Returns a dict of {name: unfitted estimator}.
    Extend this dict to add more classifiers without touching other modules.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            solver="lbfgs",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,         # needed for predict_proba
            random_state=42,
        ),
    }


# ── Training ──────────────────────────────────────────────────────────────────
def train_model(model, X_train: np.ndarray, y_train: np.ndarray):
    """
    Fits a single sklearn estimator.

    Parameters
    ----------
    model    : unfitted sklearn estimator
    X_train  : (n_samples, n_features) scaled feature matrix
    y_train  : (n_samples,) binary labels

    Returns
    -------
    Fitted estimator
    """
    model.fit(X_train, y_train)                   # <<BUILTIN>> sklearn .fit()
    return model


def train_all_models(X_train, y_train) -> Dict:
    """Trains every model in the registry and returns {name: fitted_model}."""
    fitted = {}
    for name, mdl in get_models().items():
        fitted[name] = train_model(mdl, X_train, y_train)
    return fitted


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Returns a dict containing:
      accuracy, confusion_matrix, classification_report,
      roc_auc, y_pred, y_proba
    """
    y_pred  = model.predict(X_test)               # <<BUILTIN>> sklearn .predict()
    y_proba = model.predict_proba(X_test)[:, 1]   # <<BUILTIN>> sklearn .predict_proba()

    return {
        "accuracy":              float(accuracy_score(y_test, y_pred)),   # <<BUILTIN>>
        "confusion_matrix":      confusion_matrix(y_test, y_pred),        # <<BUILTIN>>
        "classification_report": classification_report(                   # <<BUILTIN>>
            y_test, y_pred, target_names=["No Disease", "Disease"]
        ),
        "roc_auc":               float(roc_auc_score(y_test, y_proba)),   # <<BUILTIN>>
        "y_pred":                y_pred,
        "y_proba":               y_proba,
    }


def compare_models(fitted_models: Dict, X_test, y_test) -> pd.DataFrame:
    """
    Runs evaluate_model on every fitted model and returns a summary DataFrame.
    """
    rows = []
    for name, mdl in fitted_models.items():
        ev = evaluate_model(mdl, X_test, y_test)
        rows.append({
            "Model":    name,
            "Accuracy": round(ev["accuracy"] * 100, 2),
            "ROC-AUC":  round(ev["roc_auc"],        4),
        })
    return pd.DataFrame(rows).sort_values("Accuracy", ascending=False)  # <<BUILTIN>>


# ── Feature importance ────────────────────────────────────────────────────────
def get_feature_importance(model, feature_names) -> pd.Series:
    """
    Extracts feature importance from:
      • LogisticRegression  → |coefficients|
      • RandomForest        → .feature_importances_
      • SVM                 → falls back to uniform weights (RBF has no direct FI)

    Returns a pd.Series sorted descending by importance.
    """
    model_type = type(model).__name__

    if model_type == "LogisticRegression":
        # Coefficients (absolute value = importance magnitude)
        coef = np.abs(model.coef_[0])                  # <<BUILTIN>> model.coef_
    elif model_type == "RandomForestClassifier":
        coef = model.feature_importances_              # <<BUILTIN>> model.feature_importances_
    else:
        # SVM (RBF) has no native FI → uniform placeholder
        coef = np.ones(len(feature_names)) / len(feature_names)

    series = pd.Series(coef, index=feature_names)     # <<BUILTIN>> pd.Series
    return series.sort_values(ascending=False)         # <<BUILTIN>> sort_values


# ── Prediction (single patient) ───────────────────────────────────────────────
def predict_patient(model, scaler, feature_values: list) -> Tuple[int, float]:
    """
    Makes a prediction for one patient.

    Parameters
    ----------
    model          : fitted sklearn estimator
    scaler         : fitted StandardScaler
    feature_values : list of 13 raw feature values (same order as FEATURE_COLUMNS)

    Returns
    -------
    (prediction: int, risk_probability: float 0–1)
    """
    arr    = np.array(feature_values).reshape(1, -1)  # <<BUILTIN>> np.array / reshape
    scaled = scaler.transform(arr)                    # <<BUILTIN>> scaler.transform
    pred   = int(model.predict(scaled)[0])            # <<BUILTIN>> sklearn .predict
    prob   = float(model.predict_proba(scaled)[0][1]) # <<BUILTIN>> sklearn .predict_proba
    return pred, prob


# ── Persistence ───────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")

def save_artifacts(model, scaler, model_name: str):
    """Saves fitted model + scaler to disk using joblib."""
    os.makedirs(MODEL_DIR, exist_ok=True)            # <<BUILTIN>> os.makedirs
    safe_name = model_name.replace(" ", "_").lower()
    joblib.dump(model,  os.path.join(MODEL_DIR, f"{safe_name}_model.pkl"))  # <<BUILTIN>>
    joblib.dump(scaler, os.path.join(MODEL_DIR, f"{safe_name}_scaler.pkl")) # <<BUILTIN>>


def load_artifacts(model_name: str):
    """Loads a previously saved model + scaler from disk."""
    safe_name = model_name.replace(" ", "_").lower()
    model  = joblib.load(os.path.join(MODEL_DIR, f"{safe_name}_model.pkl")) # <<BUILTIN>>
    scaler = joblib.load(os.path.join(MODEL_DIR, f"{safe_name}_scaler.pkl"))
    return model, scaler


def artifacts_exist(model_name: str) -> bool:
    """Returns True if saved artifacts are found for the given model name."""
    safe_name = model_name.replace(" ", "_").lower()
    m_path = os.path.join(MODEL_DIR, f"{safe_name}_model.pkl")
    s_path = os.path.join(MODEL_DIR, f"{safe_name}_scaler.pkl")
    return os.path.exists(m_path) and os.path.exists(s_path)  # <<BUILTIN>> os.path.exists
