"""
history.py
──────────
Logs every patient prediction to a local CSV file so users can review
past results and track trends over time.

Built-in / standard-library functions highlighted with  # <<BUILTIN>>
"""

import os
import csv
from datetime import datetime                         # <<BUILTIN>> stdlib datetime

import pandas as pd

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "prediction_history.csv")

HISTORY_COLUMNS = [
    "timestamp", "model_used",
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal",
    "prediction", "risk_pct",
]


def _ensure_file():
    """Creates the CSV with header row if it doesn't exist yet."""
    if not os.path.exists(HISTORY_FILE):              # <<BUILTIN>> os.path.exists
        with open(HISTORY_FILE, "w", newline="") as f: # <<BUILTIN>> open / newline
            writer = csv.writer(f)                    # <<BUILTIN>> csv.writer
            writer.writerow(HISTORY_COLUMNS)          # <<BUILTIN>> writerow


def log_prediction(feature_values: list, prediction: int,
                   risk_pct: float, model_name: str):
    """
    Appends one row to the history CSV.

    Parameters
    ----------
    feature_values : 13-element list matching FEATURE_COLUMNS order
    prediction     : 0 or 1
    risk_pct       : float 0–100
    model_name     : str
    """
    _ensure_file()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # <<BUILTIN>> strftime
    row = [timestamp, model_name] + feature_values + [prediction, round(risk_pct, 2)]

    with open(HISTORY_FILE, "a", newline="") as f:    # <<BUILTIN>> open with append mode
        writer = csv.writer(f)
        writer.writerow(row)


def load_history() -> pd.DataFrame:
    """
    Loads the full prediction history as a DataFrame.
    Returns an empty DataFrame if no history exists yet.
    """
    _ensure_file()
    try:
        df = pd.read_csv(HISTORY_FILE)                # <<BUILTIN>> pd.read_csv
        return df
    except pd.errors.EmptyDataError:                  # <<BUILTIN>> pd.errors
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def clear_history():
    """Deletes the history file (user-triggered from UI)."""
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)                       # <<BUILTIN>> os.remove
