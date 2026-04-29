"""
app.py  ── Heart Disease Detection Simulator
─────────────────────────────────────────────
Run with:
    streamlit run app.py

Pages
-----
  🏠  Home          – dataset overview & EDA charts
  🔬  Predict       – enter patient data, get risk prediction
  📊  Model Report  – accuracy, confusion matrix, feature importance
  📜  History       – past predictions log

Built-in / standard-library functions highlighted with  # <<BUILTIN>>
"""

import os
import sys

import numpy  as np
import pandas as pd
import streamlit as st                              # <<BUILTIN>> Streamlit UI framework

# ── Resolve local imports regardless of working directory ─────────────────────
sys.path.insert(0, os.path.dirname(__file__))       # <<BUILTIN>> sys.path

from data_processor  import (
    get_processed_data, FEATURE_COLUMNS, FEATURE_LABELS,
)
from model           import (
    train_all_models, evaluate_model, compare_models,
    get_feature_importance, predict_patient,
    save_artifacts, load_artifacts, artifacts_exist,
)
from visualizations  import (
    plot_correlation_heatmap, plot_target_distribution,
    plot_age_distribution, plot_feature_importance,
    plot_confusion_matrix, plot_model_comparison,
    plot_chol_bp_scatter, plot_maxhr_age,
)
from history import log_prediction, load_history, clear_history


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(                                 # <<BUILTIN>> st.set_page_config
    page_title = "Heart Disease Simulator",
    page_icon  = "❤️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global font & background ── */
    html, body, [class*="css"] {
        font-family: 'Segoe UI', sans-serif;
    }
    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }

    /* ── Metric cards ── */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,.08);
        border-left: 4px solid #457B9D;
    }
    .metric-card h2 { margin: 0; font-size: 2rem; color: #1D3557; }
    .metric-card p  { margin: 4px 0 0; color: #888; font-size: .85rem; }

    /* ── Risk result boxes ── */
    .risk-high {
        background: linear-gradient(135deg, #E63946, #c1121f);
        color: white; border-radius: 14px;
        padding: 24px; text-align: center;
        box-shadow: 0 4px 20px rgba(230,57,70,.35);
    }
    .risk-low {
        background: linear-gradient(135deg, #2dc653, #1a8a3c);
        color: white; border-radius: 14px;
        padding: 24px; text-align: center;
        box-shadow: 0 4px 20px rgba(45,198,83,.3);
    }
    .risk-title { font-size: 1.8rem; font-weight: 800; margin: 0; }
    .risk-sub   { font-size: 1rem;   margin: 6px 0 0;  opacity: .9; }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.25rem; font-weight: 700;
        color: #1D3557; border-bottom: 2px solid #457B9D;
        padding-bottom: 6px; margin: 20px 0 14px;
    }
    /* ── Probability bar ── */
    .prob-bar-container {
        background: #e9ecef; border-radius: 20px;
        height: 28px; width: 100%; overflow: hidden;
        margin: 8px 0;
    }
    .prob-bar-fill {
        height: 100%; border-radius: 20px;
        display: flex; align-items: center;
        justify-content: flex-end; padding-right: 10px;
        font-weight: 700; font-size: .9rem; color: white;
        transition: width .6s ease;
    }
</style>
""", unsafe_allow_html=True)                        # <<BUILTIN>> st.markdown


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE – cache heavy computations across reruns
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_data                                      # <<BUILTIN>> st.cache_data decorator
def load_and_train():
    """
    Runs the full pipeline once and caches the result.
    Subsequent reruns read from cache instead of retraining.
    """
    clean_df, (X_train, X_test, y_train, y_test, scaler, feat_names) = get_processed_data()
    fitted_models = train_all_models(X_train, y_train)

    # Save every model to disk for persistence
    for name, mdl in fitted_models.items():
        save_artifacts(mdl, scaler, name)

    evaluations = {
        name: evaluate_model(mdl, X_test, y_test)
        for name, mdl in fitted_models.items()
    }
    comparison = compare_models(fitted_models, X_test, y_test)

    return clean_df, fitted_models, scaler, evaluations, comparison, feat_names


with st.spinner("⚙️ Loading dataset & training models (first run may take ~10 s)…"):
    clean_df, fitted_models, scaler, evaluations, comparison, feat_names = load_and_train()


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR – navigation + model selector
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ❤️ Heart Disease\nDetection Simulator")
    st.markdown("---")

    page = st.radio(                                # <<BUILTIN>> st.radio
        "Navigate",
        ["🏠  Home", "🔬  Predict", "📊  Model Report", "📜  History"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**Active Model**")
    model_choice = st.selectbox(                    # <<BUILTIN>> st.selectbox
        "Select ML model",
        list(fitted_models.keys()),                 # <<BUILTIN>> dict.keys()
        label_visibility="collapsed",
    )

    active_model = fitted_models[model_choice]
    active_eval  = evaluations[model_choice]

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:.82rem;color:#aaa;line-height:1.7'>
    📦 <b>Dataset</b>: UCI Heart Disease<br>
    🧪 <b>Samples</b>: {len(clean_df)}<br>
    🎯 <b>Active Model</b>: {model_choice}<br>
    ✅ <b>Accuracy</b>: {active_eval['accuracy']*100:.1f}%
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":

    st.title("❤️ Heart Disease Detection Simulator")
    st.markdown(
        "An interactive ML-powered tool that predicts heart disease risk "
        "from patient medical data.  \n"
        "**Dataset**: UCI Cleveland Heart Disease Dataset (303 real + synthetic augmentation)"
    )

    # ── KPI cards ─────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)                 # <<BUILTIN>> st.columns
    disease_rate = int(clean_df["target"].mean() * 100)
    best_acc     = comparison["Accuracy"].max()
    n_features   = len(FEATURE_COLUMNS)

    for col, val, label in [
        (c1, len(clean_df), "Total Records"),
        (c2, n_features,    "Input Features"),
        (c3, f"{disease_rate}%", "Disease Prevalence"),
        (c4, f"{best_acc:.1f}%", "Best Model Accuracy"),
    ]:
        col.markdown(
            f'<div class="metric-card"><h2>{val}</h2><p>{label}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── EDA row 1 ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Exploratory Data Analysis</div>',
                unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Target Class Distribution**")
        st.pyplot(plot_target_distribution(clean_df))  # <<BUILTIN>> st.pyplot
    with col_b:
        st.markdown("**Age Distribution by Diagnosis**")
        st.pyplot(plot_age_distribution(clean_df))

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("**Blood Pressure vs Cholesterol**")
        st.pyplot(plot_chol_bp_scatter(clean_df))
    with col_d:
        st.markdown("**Age vs Max Heart Rate**")
        st.pyplot(plot_maxhr_age(clean_df))

    st.markdown("**Feature Correlation Heatmap**")
    st.pyplot(plot_correlation_heatmap(clean_df))

    # ── Raw data preview ──────────────────────────────────────────────────────
    with st.expander("🔍 View Raw Dataset"):        # <<BUILTIN>> st.expander
        st.dataframe(clean_df, use_container_width=True)  # <<BUILTIN>> st.dataframe
        st.caption(f"Shape: {clean_df.shape[0]} rows × {clean_df.shape[1]} columns")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬  Predict":

    st.title("🔬 Patient Risk Predictor")
    st.markdown(
        f"Adjust the sliders to enter patient data.  "
        f"Active model: **{model_choice}**"
    )

    st.markdown("---")

    # ── Input widgets ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">👤 Patient Data Input</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age (years)", 20, 80, 55)  # <<BUILTIN>> st.slider
        sex = st.selectbox("Sex", options=[0, 1],
                           format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
        cp  = st.selectbox("Chest Pain Type",
                           options=[0, 1, 2, 3],
                           format_func=lambda x: {
                               0: "0 – Typical Angina",
                               1: "1 – Atypical Angina",
                               2: "2 – Non-Anginal Pain",
                               3: "3 – Asymptomatic",
                           }[x])
        trestbps = st.slider("Resting BP (mm Hg)", 80, 210, 130)
        chol     = st.slider("Cholesterol (mg/dl)", 100, 600, 240)

    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl",
                           options=[0, 1],
                           format_func=lambda x: "False (0)" if x == 0 else "True (1)")
        restecg = st.selectbox("Resting ECG Results",
                               options=[0, 1, 2],
                               format_func=lambda x: {
                                   0: "0 – Normal",
                                   1: "1 – ST-T Abnormality",
                                   2: "2 – LV Hypertrophy",
                               }[x])
        thalach = st.slider("Max Heart Rate Achieved", 60, 210, 150)
        exang   = st.selectbox("Exercise-Induced Angina",
                               options=[0, 1],
                               format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

    with col3:
        oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope   = st.selectbox("Slope of ST Segment",
                               options=[0, 1, 2],
                               format_func=lambda x: {
                                   0: "0 – Upsloping",
                                   1: "1 – Flat",
                                   2: "2 – Downsloping",
                               }[x])
        ca   = st.selectbox("Major Vessels Coloured (0–3)",
                            options=[0, 1, 2, 3])
        thal = st.selectbox("Thalassemia",
                            options=[0, 1, 2],
                            format_func=lambda x: {
                                0: "0 – Normal",
                                1: "1 – Fixed Defect",
                                2: "2 – Reversible Defect",
                            }[x])

    feature_values = [
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak, slope, ca, thal,
    ]

    st.markdown("---")

    # ── Predict button ────────────────────────────────────────────────────────
    predict_btn = st.button("🫀 Predict Heart Disease Risk",
                            use_container_width=True)  # <<BUILTIN>> st.button

    if predict_btn:
        pred, prob = predict_patient(active_model, scaler, feature_values)
        risk_pct   = prob * 100

        # Log to history
        log_prediction(feature_values, pred, risk_pct, model_choice)

        st.markdown("---")
        st.markdown('<div class="section-header">🩺 Prediction Result</div>',
                    unsafe_allow_html=True)

        res_col, bar_col = st.columns([1, 2])

        with res_col:
            if pred == 1:
                st.markdown(f"""
                <div class="risk-high">
                  <p class="risk-title">⚠️ HIGH RISK</p>
                  <p class="risk-sub">Heart Disease Detected</p>
                  <p class="risk-sub" style="font-size:1.4rem;font-weight:800">
                    {risk_pct:.1f}% probability
                  </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="risk-low">
                  <p class="risk-title">✅ LOW RISK</p>
                  <p class="risk-sub">No Heart Disease Detected</p>
                  <p class="risk-sub" style="font-size:1.4rem;font-weight:800">
                    {risk_pct:.1f}% probability
                  </p>
                </div>
                """, unsafe_allow_html=True)

        with bar_col:
            st.markdown("**Risk Probability Gauge**")
            bar_color = "#E63946" if risk_pct > 50 else "#2dc653"
            st.markdown(f"""
            <div class="prob-bar-container">
              <div class="prob-bar-fill"
                   style="width:{risk_pct:.1f}%; background:{bar_color};">
                {risk_pct:.1f}%
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Breakdown metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Risk %",    f"{risk_pct:.1f}%")   # <<BUILTIN>> st.metric
            m2.metric("No-Disease", f"{100-risk_pct:.1f}%")
            m3.metric("Model",     model_choice[:8])

            # Advisory note
            if pred == 1:
                st.error("⚠️ This patient shows signs consistent with heart disease. "
                         "Please consult a medical professional immediately.")
            else:
                st.success("✅ Low risk detected. Continue routine check-ups and maintain "
                           "a healthy lifestyle.")

        # ── Feature contribution table ─────────────────────────────────────
        with st.expander("📋 Patient Summary Table"):
            summary = pd.DataFrame({
                "Feature":     [FEATURE_LABELS.get(f, f) for f in FEATURE_COLUMNS],
                "Input Value": feature_values,
            })
            st.dataframe(summary, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – MODEL REPORT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Model Report":

    st.title("📊 Model Performance Report")
    st.markdown(f"Showing report for **{model_choice}**")

    ev = active_eval

    # ── Metrics row ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Performance Metrics</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy",  f"{ev['accuracy']*100:.2f}%")
    c2.metric("ROC-AUC",   f"{ev['roc_auc']:.4f}")
    n_pos = int(ev["y_pred"].sum())
    c3.metric("Predicted Positive", n_pos)

    # ── Classification report ──────────────────────────────────────────────
    st.markdown('<div class="section-header">Classification Report</div>',
                unsafe_allow_html=True)
    st.code(ev["classification_report"], language=None)   # <<BUILTIN>> st.code

    # ── Confusion matrix ──────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Confusion Matrix**")
        st.pyplot(plot_confusion_matrix(ev["confusion_matrix"], model_choice))

    # ── Feature importance ────────────────────────────────────────────────
    with col_b:
        st.markdown("**Feature Importance**")
        fi = get_feature_importance(active_model, feat_names)
        st.pyplot(plot_feature_importance(fi, model_choice))

    # ── Model comparison ──────────────────────────────────────────────────
    st.markdown('<div class="section-header">🏆 All Models Comparison</div>',
                unsafe_allow_html=True)

    cmp_col1, cmp_col2 = st.columns([1, 2])
    with cmp_col1:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    with cmp_col2:
        st.pyplot(plot_model_comparison(comparison))

    # ── Per-model detailed eval ───────────────────────────────────────────
    with st.expander("🔍 Detailed Metrics — All Models"):
        for name, ev_m in evaluations.items():
            st.markdown(f"**{name}**")
            st.code(ev_m["classification_report"], language=None)
            st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – HISTORY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📜  History":

    st.title("📜 Prediction History")
    st.markdown("Every prediction you make is logged here automatically.")

    hist_df = load_history()

    if hist_df.empty:
        st.info("No predictions yet. Head over to the **🔬 Predict** page to get started!")
    else:
        # ── Summary stats ─────────────────────────────────────────────────
        total     = len(hist_df)
        n_high    = int((hist_df["prediction"] == 1).sum())   # <<BUILTIN>> sum
        avg_risk  = hist_df["risk_pct"].mean()                # <<BUILTIN>> .mean()

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Predictions", total)
        c2.metric("High-Risk Cases",   n_high)
        c3.metric("Avg Risk Score",    f"{avg_risk:.1f}%")

        st.markdown("---")

        # ── Risk trend line chart ─────────────────────────────────────────
        st.markdown("**Risk % Over Time**")
        chart_data = hist_df[["timestamp", "risk_pct"]].copy()
        chart_data.index = range(len(chart_data))           # <<BUILTIN>> range
        st.line_chart(chart_data.set_index("timestamp")["risk_pct"])  # <<BUILTIN>> st.line_chart

        st.markdown("---")

        # ── Full history table ─────────────────────────────────────────────
        st.markdown("**Full Log**")
        st.dataframe(
            hist_df.sort_values("timestamp", ascending=False),  # <<BUILTIN>> sort_values
            use_container_width=True,
        )

        # ── Clear button ──────────────────────────────────────────────────
        if st.button("🗑️ Clear All History"):
            clear_history()
            st.success("History cleared!")
            st.rerun()                                      # <<BUILTIN>> st.rerun


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<hr style='margin-top:40px;border:1px solid #e0e0e0'>
<p style='text-align:center;color:#aaa;font-size:.8rem'>
  ❤️ Heart Disease Detection Simulator &nbsp;|&nbsp;
  UCI Cleveland Dataset &nbsp;|&nbsp;
  Built with Python · scikit-learn · Streamlit &nbsp;|&nbsp;
  <em>For educational purposes only – not a medical device</em>
</p>
""", unsafe_allow_html=True)
