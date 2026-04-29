"""
visualizations.py
─────────────────
All matplotlib / seaborn chart-generation functions.
Every function returns a matplotlib Figure so Streamlit can render it
via  st.pyplot(fig).

Built-in / standard-library functions highlighted with  # <<BUILTIN>>
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt               # <<BUILTIN>> plotting
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns                         # <<BUILTIN>> statistical visualisations

# ── Shared style ──────────────────────────────────────────────────────────────
PALETTE_RED  = "#E63946"
PALETTE_BLUE = "#457B9D"
PALETTE_BG   = "#F8F9FA"

sns.set_theme(style="whitegrid", palette="muted")  # <<BUILTIN>> sns.set_theme


# ── 1. Correlation heat-map ───────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """
    Pearson correlation matrix of all features + target.
    """
    fig, ax = plt.subplots(figsize=(12, 9))            # <<BUILTIN>> plt.subplots
    corr = df.corr(numeric_only=True)                  # <<BUILTIN>> df.corr

    cmap = LinearSegmentedColormap.from_list(
        "rg", [PALETTE_BLUE, "white", PALETTE_RED]
    )

    sns.heatmap(                                       # <<BUILTIN>> sns.heatmap
        corr,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()                                 # <<BUILTIN>> fig.tight_layout
    return fig


# ── 2. Target distribution bar chart ─────────────────────────────────────────
def plot_target_distribution(df: pd.DataFrame) -> plt.Figure:
    """Bar chart showing class balance in the dataset."""
    counts = df["target"].value_counts().sort_index()  # <<BUILTIN>> value_counts
    labels = ["No Disease (0)", "Disease (1)"]
    colors = [PALETTE_BLUE, PALETTE_RED]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5, edgecolor="white")

    for bar, val in zip(bars, counts.values):          # <<BUILTIN>> zip
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            str(val),
            ha="center", va="bottom", fontweight="bold",
        )

    ax.set_title("Target Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    return fig


# ── 3. Age distribution histogram ─────────────────────────────────────────────
def plot_age_distribution(df: pd.DataFrame) -> plt.Figure:
    """Overlapping age histograms for each target class."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for target_val, color, label in [
        (0, PALETTE_BLUE, "No Disease"),
        (1, PALETTE_RED,  "Disease"),
    ]:
        subset = df[df["target"] == target_val]["age"]
        ax.hist(                                       # <<BUILTIN>> ax.hist
            subset, bins=20, alpha=0.6,
            color=color, label=label, edgecolor="white",
        )

    ax.set_title("Age Distribution by Diagnosis", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Count")
    ax.legend()                                        # <<BUILTIN>> ax.legend
    fig.tight_layout()
    return fig


# ── 4. Feature importance bar chart ──────────────────────────────────────────
def plot_feature_importance(importance_series: pd.Series, model_name: str) -> plt.Figure:
    """
    Horizontal bar chart of feature importances / coefficients.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = [
        PALETTE_RED if v >= importance_series.median() else PALETTE_BLUE
        for v in importance_series.values
    ]

    ax.barh(
        importance_series.index[::-1],                 # <<BUILTIN>> index[::-1] reversal
        importance_series.values[::-1],
        color=colors[::-1],
        edgecolor="white",
        height=0.6,
    )
    ax.set_title(
        f"Feature Importance — {model_name}",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("Importance Score")

    high_patch = mpatches.Patch(color=PALETTE_RED,  label="High importance")
    low_patch  = mpatches.Patch(color=PALETTE_BLUE, label="Low importance")
    ax.legend(handles=[high_patch, low_patch], loc="lower right")

    fig.tight_layout()
    return fig


# ── 5. Confusion matrix heat-map ──────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, model_name: str) -> plt.Figure:
    """Annotated confusion matrix with percentage labels."""
    fig, ax = plt.subplots(figsize=(5, 4))
    total = cm.sum()                                   # <<BUILTIN>> np.ndarray.sum

    annot = np.array(
        [[f"{v}\n({v/total*100:.1f}%)" for v in row] for row in cm]
    )                                                  # <<BUILTIN>> list comprehension

    sns.heatmap(                                       # <<BUILTIN>> sns.heatmap
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        ax=ax,
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        linewidths=1,
        linecolor="white",
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    return fig


# ── 6. Model comparison bar chart ─────────────────────────────────────────────
def plot_model_comparison(comparison_df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart comparing accuracy and ROC-AUC across models."""
    models    = comparison_df["Model"].tolist()        # <<BUILTIN>> list()
    accuracy  = comparison_df["Accuracy"].tolist()
    roc_auc   = (comparison_df["ROC-AUC"] * 100).tolist()

    x     = np.arange(len(models))                    # <<BUILTIN>> np.arange
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - width/2, accuracy, width, label="Accuracy (%)",  color=PALETTE_BLUE)
    b2 = ax.bar(x + width/2, roc_auc,  width, label="ROC-AUC × 100", color=PALETTE_RED)

    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)                                   # <<BUILTIN>> set_xticks
    ax.set_xticklabels(models)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    return fig


# ── 7. Cholesterol & BP scatter ───────────────────────────────────────────────
def plot_chol_bp_scatter(df: pd.DataFrame) -> plt.Figure:
    """Scatter of cholesterol vs resting BP, coloured by target."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for target_val, color, label in [
        (0, PALETTE_BLUE, "No Disease"),
        (1, PALETTE_RED,  "Disease"),
    ]:
        sub = df[df["target"] == target_val]
        ax.scatter(                                    # <<BUILTIN>> ax.scatter
            sub["trestbps"], sub["chol"],
            c=color, label=label, alpha=0.5, s=30, edgecolors="none",
        )

    ax.set_xlabel("Resting Blood Pressure (mm Hg)")
    ax.set_ylabel("Cholesterol (mg/dl)")
    ax.set_title("Blood Pressure vs Cholesterol", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    return fig


# ── 8. Max HR vs Age scatter ──────────────────────────────────────────────────
def plot_maxhr_age(df: pd.DataFrame) -> plt.Figure:
    """Max heart rate vs age, coloured by target."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for target_val, color, label in [
        (0, PALETTE_BLUE, "No Disease"),
        (1, PALETTE_RED,  "Disease"),
    ]:
        sub = df[df["target"] == target_val]
        ax.scatter(sub["age"], sub["thalach"], c=color, label=label,
                   alpha=0.5, s=30, edgecolors="none")

    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Max Heart Rate Achieved")
    ax.set_title("Age vs Max Heart Rate", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    return fig
