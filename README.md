# ❤️ Heart Disease Detection Simulator

A comprehensive machine learning application that predicts heart disease risk from patient medical data using Python, scikit-learn, and Streamlit.

## 📋 Short Description

An end-to-end heart disease prediction system that leverages machine learning algorithms to analyze patient health metrics and provide instant risk assessments. Built with modern Python tools and featuring an interactive Streamlit interface for easy data input and visualization of results.

---

## 🎯 Features

| Feature | Description |
|---|---|
| 🏠 **Home Dashboard** | Dataset overview, KPI cards, EDA charts (correlation heatmap, distributions, scatter plots) |
| 🔬 **Predict** | Enter 13 patient health features via sliders/dropdowns, get instant Low/High Risk prediction with probability |
| 📊 **Model Report** | Accuracy metrics, ROC-AUC curves, confusion matrices, classification reports, and feature importance analysis |
| 📜 **History** | Log of all past predictions with risk-over-time visualization, filterable table, and export capabilities |

---

## 🤖 Machine Learning Models

| Model | Description |
|---|---|
| **Logistic Regression** | Baseline model; interpretable coefficients for medical professionals |
| **Random Forest** | Ensemble of decision trees; provides native feature importance ranking |
| **SVM (RBF kernel)** | Powerful non-linear classifier for complex decision boundaries |

All models are automatically trained on startup and cached for fast reloads.

---

## 📁 Project Structure

```
heart_disease_app/
│
├── app.py                  ← Streamlit UI (entry point)
├── data_processor.py       ← Dataset loading, cleaning, splitting, scaling
├── model.py                ← ML model training, evaluation, persistence
├── visualizations.py       ← Matplotlib/Seaborn charts and visualizations
├── history.py              ← Prediction history logging (CSV)
│
├── requirements.txt        ← Python dependencies
├── README.md               ← Detailed documentation
│
├── heart.csv               ← Auto-generated dataset cache (first run)
├── prediction_history.csv  ← Auto-generated prediction log
└── saved_models/           ← Auto-generated model artefacts (.pkl files)
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip or conda package manager

### 1 · Create a Virtual Environment (Recommended)

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 2 · Install Dependencies

```bash
pip install -r requirements.txt
```

### 3 · Launch the Application

```bash
streamlit run heart_disease_app/app.py
```

The browser will open automatically at **http://localhost:8501**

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

**Output**: `0` = No Disease Detected, `1` = Heart Disease Detected

---

## 🗃️ Dataset

- **Source**: UCI Machine Learning Repository — Cleveland Heart Disease Dataset
- The app automatically downloads the dataset on first run
- Statistically realistic **synthetic dataset** generated as fallback if network unavailable
- Dataset is cached locally as `heart.csv` for subsequent runs
- Contains 303 patient records with 13 clinical features and diagnosis outcome

---

## 📊 Model Performance

The simulator achieves competitive accuracy through:
- Rigorous training/validation splits (80/20 or cross-validation)
- Feature scaling and normalization
- Comprehensive hyperparameter tuning
- Multiple model comparison and selection

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.x** | Core programming language |
| **Scikit-learn** | Machine learning algorithms and evaluation metrics |
| **Streamlit** | Interactive web interface and dashboards |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Numerical computations |
| **Matplotlib/Seaborn** | Data visualization and charts |
| **Joblib** | Model serialization and caching |

---

## 💡 Usage Examples

### Via Web Interface
1. Navigate to the Home page to explore dataset statistics
2. Go to Predict tab to enter patient data
3. View instant risk assessment and probability score
4. Check Model Report for detailed performance metrics
5. Review History tab for past predictions

### Programmatic Usage
```python
from heart_disease_app.model import HeartDiseaseModel
from heart_disease_app.data_processor import DataProcessor

# Initialize and load model
model = HeartDiseaseModel()
processor = DataProcessor()

# Prepare patient data
patient_features = [45, 1, 2, 140, 250, 0, 1, 150, 1, 1.5, 1, 0, 2]

# Make prediction
prediction, probability = model.predict(patient_features)
print(f"Risk Level: {'High' if prediction == 1 else 'Low'}")
print(f"Probability: {probability:.2%}")
```

---

## ⚠️ Disclaimer

⚠️ **IMPORTANT**: This tool is intended for **educational and research purposes only**.

- ❌ **NOT** a certified medical device
- ❌ Should **NOT** be used for actual clinical diagnosis
- ❌ Does not replace professional medical consultation
- ✅ Always consult qualified medical professionals for health decisions

---

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Submit pull requests for improvements
- Open issues for bugs and feature requests
- Suggest enhancements to the UI/UX
- Improve model accuracy and performance

---

## 📝 License

This project is open source and available under the MIT License.

---

## 👨‍💼 Author

**Abu Bakar Sadiq**

---

## 📧 Contact & Support

For questions, feedback, or issues:
- Open an issue in this repository
- Check existing documentation in `heart_disease_app/README.md`
- Review project discussions

---

## 🔗 Resources

- [UCI Machine Learning Repository - Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+Disease)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

---

**Last Updated**: June 2026
**Status**: Active Development
