"""
data_processor.py
─────────────────
Handles all data-related tasks:
  • Loading the UCI Heart Disease dataset (with a synthetic fallback)
  • Cleaning / imputing missing values
  • Feature engineering
  • Train / test splitting
  • Feature scaling (StandardScaler)

Built-in / standard-library functions highlighted with  # <<BUILTIN>>
"""

import io
import os

import numpy as np                          # array maths
import pandas as pd                         # data frames
from sklearn.model_selection import train_test_split   # <<BUILTIN>> sklearn split
from sklearn.preprocessing import StandardScaler        # <<BUILTIN>> z-score scaler

# ── Column metadata ──────────────────────────────────────────────────────────
FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal",
]
TARGET_COLUMN = "target"
ALL_COLUMNS   = FEATURE_COLUMNS + [TARGET_COLUMN]

# Human-readable labels used in the Streamlit UI
FEATURE_LABELS = {
    "age":      "Age (years)",
    "sex":      "Sex (1 = Male, 0 = Female)",
    "cp":       "Chest Pain Type (0–3)",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol":     "Serum Cholesterol (mg/dl)",
    "fbs":      "Fasting Blood Sugar > 120 mg/dl (1 = True)",
    "restecg":  "Resting ECG Results (0–2)",
    "thalach":  "Max Heart Rate Achieved",
    "exang":    "Exercise-Induced Angina (1 = Yes)",
    "oldpeak":  "ST Depression (oldpeak)",
    "slope":    "Slope of Peak Exercise ST (0–2)",
    "ca":       "Number of Major Vessels (0–3)",
    "thal":     "Thalassemia (0 = Normal, 1 = Fixed, 2 = Reversible)",
}

# ── Synthetic data generation (fallback when network is unavailable) ──────────
def _make_synthetic_dataset(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Creates a realistic synthetic dataset that mirrors the UCI distribution.
    Used as a fallback when the live UCI file cannot be fetched.
    """
    rng = np.random.default_rng(seed)          # <<BUILTIN>> numpy RNG

    age      = rng.integers(29, 78, n)
    sex      = rng.integers(0, 2, n)
    cp       = rng.integers(0, 4, n)
    trestbps = rng.integers(94, 200, n)
    chol     = rng.integers(126, 565, n)
    fbs      = (chol > 120).astype(int)
    restecg  = rng.integers(0, 3, n)
    thalach  = rng.integers(71, 202, n)
    exang    = rng.integers(0, 2, n)
    oldpeak  = np.round(rng.uniform(0.0, 6.2, n), 1)
    slope    = rng.integers(0, 3, n)
    ca       = rng.integers(0, 4, n)
    thal     = rng.integers(0, 3, n)

    # Simple logistic target to make data non-trivial
    log_odds = (
        -6.0
        + 0.04  * age
        - 0.5   * sex
        + 0.5   * cp
        + 0.01  * trestbps
        + 0.003 * chol
        + 0.3   * fbs
        + 0.2   * restecg
        - 0.02  * thalach
        + 0.8   * exang
        + 0.5   * oldpeak
        + 0.2   * slope
        + 0.7   * ca
        + 0.5   * thal
        + rng.normal(0, 0.5, n)
    )
    prob   = 1 / (1 + np.exp(-log_odds))       # <<BUILTIN>> sigmoid
    target = (prob > 0.5).astype(int)

    return pd.DataFrame({                       # <<BUILTIN>> pd.DataFrame
        "age": age, "sex": sex, "cp": cp,
        "trestbps": trestbps, "chol": chol, "fbs": fbs,
        "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca,
        "thal": thal, "target": target,
    })


# ── Dataset loader ────────────────────────────────────────────────────────────
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

def load_raw_data() -> pd.DataFrame:
    """
    Tries to load the real UCI Cleveland Heart Disease dataset.
    Falls back to synthetic data if the file cannot be fetched.

    Returns
    -------
    pd.DataFrame  with columns defined in ALL_COLUMNS
    """
    local_cache = os.path.join(os.path.dirname(__file__), "heart.csv")

    # 1. Local CSV cache (fastest path)
    if os.path.exists(local_cache):                      # <<BUILTIN>> os.path.exists
        df = pd.read_csv(local_cache)                    # <<BUILTIN>> pd.read_csv
        # Ensure correct column names
        if list(df.columns) == ALL_COLUMNS:
            return df

    # 2. Try fetching from UCI
    try:
        import urllib.request                            # <<BUILTIN>> stdlib URL fetch
        with urllib.request.urlopen(UCI_URL, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
        df = pd.read_csv(
            io.StringIO(raw),                            # <<BUILTIN>> io.StringIO
            header=None,
            names=ALL_COLUMNS,
        )
        df.to_csv(local_cache, index=False)              # cache for next run
        return df
    except Exception:
        pass  # network unavailable → use synthetic data

    # 3. Synthetic fallback
    df = _make_synthetic_dataset()
    df.to_csv(local_cache, index=False)
    return df


# ── Cleaning ──────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    • Replaces '?' placeholders (UCI convention) with NaN
    • Converts all columns to numeric
    • Imputes NaN with column median (robust to outliers)
    • Binarises the target column (0 = No Disease, 1 = Disease)
    """
    df = df.copy()

    # Replace UCI missing-value marker
    df = df.replace("?", np.nan)                         # <<BUILTIN>> df.replace

    # Coerce every column to float
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce") # <<BUILTIN>> pd.to_numeric

    # Median imputation per column (pandas 3.x CoW-safe assignment)
    for col in df.columns:
        if df[col].isna().any():                         # <<BUILTIN>> Series.isna
            df[col] = df[col].fillna(df[col].median())   # <<BUILTIN>> Series.fillna

    # UCI target can be 0–4; binarise to 0 / 1
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] > 0).astype(int) # <<BUILTIN>> astype

    return df


# ── Splitting & scaling ───────────────────────────────────────────────────────
def prepare_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Splits data and applies StandardScaler to the features.

    Returns
    -------
    X_train, X_test, y_train, y_test : scaled numpy arrays
    scaler                            : fitted StandardScaler (save for inference)
    feature_names                     : list[str]
    """
    X = df[FEATURE_COLUMNS].values                      # <<BUILTIN>> .values → ndarray
    y = df[TARGET_COLUMN].values

    # 80 / 20 stratified split keeps class balance in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,                                     # <<BUILTIN>> sklearn stratify
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)             # <<BUILTIN>> fit_transform
    X_test  = scaler.transform(X_test)                  # <<BUILTIN>> transform

    return X_train, X_test, y_train, y_test, scaler, FEATURE_COLUMNS


# ── Convenience wrapper ───────────────────────────────────────────────────────
def get_processed_data():
    """End-to-end pipeline: load → clean → split/scale."""
    raw = load_raw_data()
    clean = clean_data(raw)
    return clean, prepare_data(clean)
