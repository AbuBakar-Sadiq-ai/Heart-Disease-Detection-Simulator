# ❤️ Heart Disease Detection Simulator

An end-to-end machine learning application that predicts heart disease risk
from patient medical data, built with Python, scikit-learn, and Streamlit.

---

## 📁 Project Structure

```
heart_disease_app/
│
├── app.py                  ← Streamlit UI (entry point)
├── data_processor.py       ← Dataset loading, cleaning, splitting, scaling
├── model.py                ← ML model training, evaluation, persistence
├── visualizations.py       ← All matplotlib / seaborn charts
├── history.py              ← Prediction history logging (CSV)
│
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
├── heart.csv               ← Auto-generated dataset cache (first run)
├── prediction_history.csv  ← Auto-generated prediction log
└── saved_models/           ← Auto-generated model artefacts (.pkl files)
```

---

## 🚀 Quick Start

### 1 · Create a virtual environment (recommended)

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 2 · Install dependencies

```bash
pip install -r requirements.txt
```

### 3 · Launch the app

```bash
streamlit run app.py
```

The browser will open automatically at **http://localhost:8501**

---

## 📋 Features

| Feature | Description |
|---|---|
| 🏠 Home | Dataset overview, KPI cards, EDA charts (correlation heatmap, distributions, scatter plots) |
| 🔬 Predict | Enter 13 patient features via sliders/dropdowns, get instant Low/High Risk result + probability bar |
| 📊 Model Report | Accuracy, ROC-AUC, confusion matrix, classification report, feature importance, model comparison |
| 📜 History | Log of all past predictions with risk-over-time chart, filterable table, and clear button |

---

## 🤖 Models Available

| Model | Notes |
|---|---|
| **Logistic Regression** | Baseline; interpretable coefficients |
| **Random Forest** | Ensemble of decision trees; native feature importance |
| **SVM (RBF kernel)** | Powerful non-linear classifier |

Switch models using the **sidebar dropdown**. All models are trained on startup and
saved to `saved_models/` for fast reload.

---

## 🔬 Input Features (UCI Cleveland Dataset)

| # | Feature | Range | Description |
|---|---|---|---|
| 1 | age | 20–80 | Age in years |
| 2 | sex | 0 / 1 | 0 = Female, 1 = Male |
| 3 | cp | 0–3 | Chest pain type |
| 4 | trestbps | 80–210 | Resting blood pressure (mm Hg) |
| 5 | chol | 100–600 | Serum cholesterol (mg/dl) |
| 6 | fbs | 0 / 1 | Fasting blood sugar > 120 mg/dl |
| 7 | restecg | 0–2 | Resting ECG results |
| 8 | thalach | 60–210 | Maximum heart rate achieved |
| 9 | exang | 0 / 1 | Exercise-induced angina |
| 10 | oldpeak | 0.0–7.0 | ST depression induced by exercise |
| 11 | slope | 0–2 | Slope of peak exercise ST segment |
| 12 | ca | 0–3 | Number of major vessels coloured by fluoroscopy |
| 13 | thal | 0–2 | 0 = Normal, 1 = Fixed defect, 2 = Reversible defect |

**Output**: `0` = No Disease, `1` = Heart Disease Detected

---

## ⚠️ Disclaimer

This tool is intended for **educational purposes only**.
It is **not** a certified medical device and should **not** be used for actual
clinical diagnosis. Always consult a qualified medical professional.

---

## 🗃️ Dataset

- **Source**: UCI Machine Learning Repository — Cleveland Heart Disease Dataset
- The app automatically downloads the dataset on first run.
- If network access is unavailable, a statistically realistic **synthetic dataset**
  is generated as a fallback.
- The dataset is cached locally as `heart.csv` for subsequent runs.
