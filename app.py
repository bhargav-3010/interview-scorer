"""
Digital Interview Performance Scoring System
============================================
A machine learning application that evaluates candidate performance
in digital interviews by analyzing facial expressions, tone, body language,
and speech quality to produce a performance score for HR teams.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Interview Performance Scorer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0f1729 50%, #0a1628 100%);
    color: #e0e8ff;
}

/* Header Banner */
.hero-banner {
    background: linear-gradient(120deg, #1a2a4a, #0f2040);
    border: 1px solid #2a4a7f;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 70% 30%, rgba(64,180,255,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    font-size: 1rem;
    color: #7bafd4;
    margin: 0;
    font-weight: 300;
}
.accent-tag {
    display: inline-block;
    background: rgba(64,180,255,0.15);
    border: 1px solid rgba(64,180,255,0.3);
    color: #40b4ff;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 1rem;
}

/* Metric Cards */
.metric-card {
    background: linear-gradient(135deg, #1a2a4a 0%, #162035 100%);
    border: 1px solid #2a3f65;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #40b4ff;
    font-family: 'JetBrains Mono', monospace;
}
.metric-label {
    font-size: 0.8rem;
    color: #7bafd4;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* Section Headers */
.section-header {
    color: #40b4ff;
    font-size: 1.1rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* Score Badge */
.score-badge {
    text-align: center;
    padding: 2rem;
    border-radius: 16px;
    margin: 1rem 0;
}
.score-badge.excellent {
    background: linear-gradient(135deg, #0a2a1a, #0f3020);
    border: 2px solid #2ecc71;
}
.score-badge.good {
    background: linear-gradient(135deg, #1a2a0a, #202f0f);
    border: 2px solid #f1c40f;
}
.score-badge.average {
    background: linear-gradient(135deg, #2a1a0a, #30200f);
    border: 2px solid #e67e22;
}
.score-badge.poor {
    background: linear-gradient(135deg, #2a0a0a, #30100f);
    border: 2px solid #e74c3c;
}
.score-number {
    font-size: 3.5rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
}
.score-label {
    font-size: 1.2rem;
    font-weight: 600;
    margin-top: 0.5rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1829 0%, #0a1420 100%);
    border-right: 1px solid #1e3a5f;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label {
    color: #7bafd4 !important;
    font-size: 0.85rem !important;
    font-weight: 500;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1a6fba, #0f4f8a);
    color: white;
    border: 1px solid #2a8fda;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    font-size: 0.9rem;
    letter-spacing: 0.5px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2a7fca, #1a5f9a);
    border-color: #40b4ff;
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(64,180,255,0.25);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0d1829;
    border-radius: 8px;
    border: 1px solid #1e3a5f;
}
.stTabs [data-baseweb="tab"] {
    color: #7bafd4;
    font-family: 'Sora', sans-serif;
    font-size: 0.85rem;
}
.stTabs [aria-selected="true"] {
    color: #40b4ff !important;
    background: #1a2a4a !important;
}

/* DataFrame */
.stDataFrame {
    border-radius: 8px;
    border: 1px solid #1e3a5f;
}

/* Info boxes */
.info-box {
    background: rgba(64,180,255,0.08);
    border: 1px solid rgba(64,180,255,0.2);
    border-left: 3px solid #40b4ff;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    font-size: 0.88rem;
    color: #b0cee8;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADING & GENERATION
# ─────────────────────────────────────────────
@st.cache_data
def generate_sample_dataset(n_samples: int = 1000) -> pd.DataFrame:
    """
    Generate a realistic synthetic interview dataset.
    In production, replace with actual interview data.
    """
    np.random.seed(42)

    data = {
        # Visual / Non-verbal cues
        "eye_contact_score":        np.clip(np.random.normal(65, 20, n_samples), 0, 100),
        "facial_expression_score":  np.clip(np.random.normal(60, 18, n_samples), 0, 100),
        "body_language_score":      np.clip(np.random.normal(62, 17, n_samples), 0, 100),
        "confidence_level":         np.clip(np.random.normal(58, 22, n_samples), 0, 100),
        "posture_score":            np.clip(np.random.normal(64, 15, n_samples), 0, 100),
        "engagement_score":         np.clip(np.random.normal(60, 20, n_samples), 0, 100),

        # Verbal / NLP features
        "speech_clarity_score":     np.clip(np.random.normal(63, 18, n_samples), 0, 100),
        "tone_score":               np.clip(np.random.normal(61, 17, n_samples), 0, 100),
        "vocabulary_richness":      np.clip(np.random.normal(55, 20, n_samples), 0, 100),
        "sentiment_score":          np.clip(np.random.normal(65, 15, n_samples), 0, 100),
        "communication_effectiveness": np.clip(np.random.normal(60, 18, n_samples), 0, 100),
        "response_relevance":       np.clip(np.random.normal(62, 17, n_samples), 0, 100),

        # Contextual metadata
        "interview_duration_min":   np.clip(np.random.normal(30, 10, n_samples), 10, 60),
        "num_questions_answered":   np.clip(np.random.randint(3, 12, n_samples), 3, 12),
        "pause_frequency":          np.clip(np.random.normal(5, 3, n_samples), 0, 20),
        "speaking_rate_wpm":        np.clip(np.random.normal(130, 30, n_samples), 60, 220),
    }

    df = pd.DataFrame(data)

    # ── Compute composite performance score ──────────────────────────────
    df["raw_performance"] = (
        0.15 * df["eye_contact_score"] +
        0.10 * df["facial_expression_score"] +
        0.12 * df["body_language_score"] +
        0.13 * df["confidence_level"] +
        0.08 * df["posture_score"] +
        0.07 * df["engagement_score"] +
        0.12 * df["speech_clarity_score"] +
        0.08 * df["tone_score"] +
        0.05 * df["vocabulary_richness"] +
        0.06 * df["sentiment_score"] +
        0.02 * df["communication_effectiveness"] +
        0.02 * df["response_relevance"]
    )

    # Penalise excessive pauses
    df["raw_performance"] -= df["pause_frequency"] * 0.3

    noise = np.random.normal(0, 3, n_samples)
    df["raw_performance"] = np.clip(df["raw_performance"] + noise, 0, 100)

    # ── Label: hiring decision ────────────────────────────────────────────
    def label(score):
        if score >= 75:   return "Highly Recommended"
        elif score >= 55: return "Recommended"
        elif score >= 40: return "Needs Improvement"
        else:             return "Not Recommended"

    df["performance_label"] = df["raw_performance"].apply(label)
    df["performance_score"] = df["raw_performance"].round(1)

    return df


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
def preprocess_data(df: pd.DataFrame):
    """
    Handle missing values, encode labels, scale features.
    Returns: X_scaled, y_encoded, scaler, label_encoder, feature_columns
    """
    feature_cols = [
        "eye_contact_score", "facial_expression_score", "body_language_score",
        "confidence_level", "posture_score", "engagement_score",
        "speech_clarity_score", "tone_score", "vocabulary_richness",
        "sentiment_score", "communication_effectiveness", "response_relevance",
        "interview_duration_min", "num_questions_answered",
        "pause_frequency", "speaking_rate_wpm"
    ]

    # Handle missing values (median imputation)
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())

    X = df[feature_cols].values
    y = df["performance_label"].values

    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_encoded, scaler, le, feature_cols


# ─────────────────────────────────────────────
# MODEL TRAINING / LOADING
# ─────────────────────────────────────────────
MODEL_PATH = "model.pkl"

@st.cache_resource
def get_trained_model(df: pd.DataFrame):
    """
    Load cached model.pkl if it exists, otherwise train from scratch.
    """
    X, y, scaler, le, feature_cols = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
    )  

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        model   = bundle["model"]
        scaler  = bundle["scaler"]
        le      = bundle["le"]
    else:
        model = GradientBoostingClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.12,
            subsample=0.85, random_state=42
        )
        model.fit(X_train, y_train)

        bundle = {"model": model, "scaler": scaler, "le": le}
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(bundle, f)

    # Evaluation on test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(
        y_test, y_pred,
        target_names=le.classes_, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    try:
        roc = roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr")
    except Exception:
        roc = None

    return model, scaler, le, feature_cols, accuracy, report, cm, roc


# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────
def predict_candidate(model, scaler, le, feature_cols, user_input: dict):
    """
    Accept user_input dict → return (label, probability_dict, performance_score).
    """
    input_df = pd.DataFrame([user_input])
    X_user   = input_df[feature_cols].values
    X_scaled = scaler.transform(X_user)

    pred_class = model.predict(X_scaled)[0]
    pred_proba = model.predict_proba(X_scaled)[0]
    label      = le.inverse_transform([pred_class])[0]
    prob_dict  = dict(zip(le.classes_, (pred_proba * 100).round(1)))

    # Composite score (weighted average of scaled features)
    weights = [
        0.15, 0.10, 0.12, 0.13, 0.08, 0.07,
        0.12, 0.08, 0.05, 0.06, 0.02, 0.02,
        0.00, 0.00, 0.00, 0.00
    ]
    raw_scores = [user_input[f] for f in feature_cols]
    perf_score = sum(w * s for w, s in zip(weights, raw_scores))
    perf_score -= user_input.get("pause_frequency", 5) * 0.3
    perf_score  = round(np.clip(perf_score, 0, 100), 1)

    return label, prob_dict, perf_score


# ─────────────────────────────────────────────
# VISUALIZATION HELPERS
# ─────────────────────────────────────────────
DARK_BG   = "#0a0e1a"
PANEL_BG  = "#0f1729"
ACCENT    = "#40b4ff"
TEXT_CLR  = "#e0e8ff"
GRID_CLR  = "#1e3a5f"

def apply_dark_style(ax, fig):
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    ax.xaxis.label.set_color(TEXT_CLR)
    ax.yaxis.label.set_color(TEXT_CLR)
    ax.title.set_color(TEXT_CLR)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.grid(color=GRID_CLR, linestyle="--", linewidth=0.5, alpha=0.6)


def plot_radar_chart(user_input: dict) -> plt.Figure:
    """Radar chart of visual & verbal scores."""
    categories = [
        "Eye Contact", "Facial Expr.", "Body Lang.",
        "Confidence", "Posture", "Engagement",
        "Speech Clarity", "Tone", "Vocabulary",
        "Sentiment", "Comm. Effect."
    ]
    keys = [
        "eye_contact_score", "facial_expression_score", "body_language_score",
        "confidence_level", "posture_score", "engagement_score",
        "speech_clarity_score", "tone_score", "vocabulary_richness",
        "sentiment_score", "communication_effectiveness"
    ]
    values = [user_input[k] for k in keys]
    values += values[:1]

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)

    ax.plot(angles, values, "o-", linewidth=2, color=ACCENT)
    ax.fill(angles, values, alpha=0.15, color=ACCENT)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=7.5, color=TEXT_CLR)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], size=7, color="#5a7aaa")
    ax.grid(color=GRID_CLR, linestyle="--", linewidth=0.5)
    ax.spines["polar"].set_color(GRID_CLR)
    ax.set_title("Competency Radar", color=TEXT_CLR, fontsize=11, pad=15)
    plt.tight_layout()
    return fig


def plot_probability_bar(prob_dict: dict) -> plt.Figure:
    """Horizontal bar chart of class probabilities."""
    labels = list(prob_dict.keys())
    values = list(prob_dict.values())
    colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
    color_map = {
        "Highly Recommended": "#2ecc71",
        "Recommended":        "#40b4ff",
        "Needs Improvement":  "#f1c40f",
        "Not Recommended":    "#e74c3c",
    }
    bar_colors = [color_map.get(l, ACCENT) for l in labels]

    fig, ax = plt.subplots(figsize=(5, 3))
    apply_dark_style(ax, fig)
    bars = ax.barh(labels, values, color=bar_colors, edgecolor=DARK_BG, height=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="left",
                color=TEXT_CLR, fontsize=9)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Probability (%)", color=TEXT_CLR)
    ax.set_title("Hiring Decision Probabilities", color=TEXT_CLR, fontsize=10)
    ax.grid(False)
    plt.tight_layout()
    return fig


def plot_feature_importance(model, feature_cols: list) -> plt.Figure:
    """Feature importance bar chart."""
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]
    top_n       = 12

    fig, ax = plt.subplots(figsize=(7, 4))
    apply_dark_style(ax, fig)

    labels = [feature_cols[i].replace("_", " ").title() for i in indices[:top_n]]
    vals   = importances[indices[:top_n]]
    palette = [ACCENT if v == vals.max() else "#2a5a8a" for v in vals]

    ax.bar(range(top_n), vals, color=palette, edgecolor=DARK_BG)
    ax.set_xticks(range(top_n))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Importance", fontsize=9)
    ax.set_title("Top Feature Importances", color=TEXT_CLR, fontsize=10)
    plt.tight_layout()
    return fig


def plot_score_distribution(df: pd.DataFrame) -> plt.Figure:
    """Performance score distribution."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    apply_dark_style(ax, fig)
    ax.hist(df["performance_score"], bins=40, color=ACCENT,
            edgecolor=DARK_BG, alpha=0.85)
    ax.axvline(df["performance_score"].mean(), color="#e74c3c",
               linestyle="--", linewidth=1.5, label=f"Mean: {df['performance_score'].mean():.1f}")
    ax.set_xlabel("Performance Score", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("Score Distribution Across Candidates", color=TEXT_CLR, fontsize=10)
    ax.legend(fontsize=8, labelcolor=TEXT_CLR, facecolor=PANEL_BG)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, classes: list) -> plt.Figure:
    """Pretty confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor(DARK_BG)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        ax=ax, linewidths=0.5, linecolor=DARK_BG,
        annot_kws={"size": 10, "color": "white"}
    )
    ax.set_xlabel("Predicted", color=TEXT_CLR, fontsize=9)
    ax.set_ylabel("Actual", color=TEXT_CLR, fontsize=9)
    ax.set_title("Confusion Matrix", color=TEXT_CLR, fontsize=10)
    ax.tick_params(colors=TEXT_CLR, labelsize=8)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# SIDEBAR INPUTS
# ─────────────────────────────────────────────
def build_sidebar() -> dict:
    """Render sidebar sliders and return user input dict."""
    st.sidebar.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem;'>
        <div style='font-size:1.8rem;'>🎯</div>
        <div style='font-size:1rem; font-weight:700; color:#40b4ff;'>Candidate Inputs</div>
        <div style='font-size:0.75rem; color:#7bafd4; margin-top:4px;'>Adjust scores from the interview session</div>
    </div>
    <hr style='border-color:#1e3a5f; margin: 0.8rem 0;'>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("**👁️ Visual / Non-verbal Cues**")
    eye_contact       = st.sidebar.slider("Eye Contact Score",        0, 100, 70, 1)
    facial_expr       = st.sidebar.slider("Facial Expression Score",  0, 100, 65, 1)
    body_language     = st.sidebar.slider("Body Language Score",      0, 100, 68, 1)
    confidence        = st.sidebar.slider("Confidence Level",         0, 100, 72, 1)
    posture           = st.sidebar.slider("Posture Score",            0, 100, 75, 1)
    engagement        = st.sidebar.slider("Engagement Score",         0, 100, 70, 1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🗣️ Verbal / NLP Metrics**")
    speech_clarity    = st.sidebar.slider("Speech Clarity Score",         0, 100, 68, 1)
    tone              = st.sidebar.slider("Tone Score",                   0, 100, 65, 1)
    vocabulary        = st.sidebar.slider("Vocabulary Richness",          0, 100, 60, 1)
    sentiment         = st.sidebar.slider("Sentiment Score",              0, 100, 70, 1)
    comm_effect       = st.sidebar.slider("Communication Effectiveness",  0, 100, 67, 1)
    relevance         = st.sidebar.slider("Response Relevance",           0, 100, 72, 1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**⏱️ Session Metadata**")
    duration          = st.sidebar.slider("Interview Duration (min)", 10, 60, 30, 1)
    num_questions     = st.sidebar.slider("Questions Answered",        3, 12,  7, 1)
    pauses            = st.sidebar.slider("Pause Frequency (count)",   0, 20,  4, 1)
    speaking_rate     = st.sidebar.slider("Speaking Rate (WPM)",      60, 220, 130, 5)

    return {
        "eye_contact_score":             eye_contact,
        "facial_expression_score":       facial_expr,
        "body_language_score":           body_language,
        "confidence_level":              confidence,
        "posture_score":                 posture,
        "engagement_score":              engagement,
        "speech_clarity_score":          speech_clarity,
        "tone_score":                    tone,
        "vocabulary_richness":           vocabulary,
        "sentiment_score":               sentiment,
        "communication_effectiveness":   comm_effect,
        "response_relevance":            relevance,
        "interview_duration_min":        duration,
        "num_questions_answered":        num_questions,
        "pause_frequency":               pauses,
        "speaking_rate_wpm":             speaking_rate,
    }


# ─────────────────────────────────────────────
# SCORE COLOR HELPERS
# ─────────────────────────────────────────────
LABEL_COLOR = {
    "Highly Recommended": "#2ecc71",
    "Recommended":        "#40b4ff",
    "Needs Improvement":  "#f1c40f",
    "Not Recommended":    "#e74c3c",
}
LABEL_EMOJI = {
    "Highly Recommended": "🏆",
    "Recommended":        "✅",
    "Needs Improvement":  "⚠️",
    "Not Recommended":    "❌",
}
LABEL_CSS_CLASS = {
    "Highly Recommended": "excellent",
    "Recommended":        "good",
    "Needs Improvement":  "average",
    "Not Recommended":    "poor",
}


# ─────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────
def main():
    # ── Hero Banner ────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
        <div class="accent-tag">🤖 ML · NLP · Computer Vision</div>
        <div class="hero-title">Digital Interview Performance Scorer</div>
        <div class="hero-subtitle">
            AI-powered evaluation of candidate performance through facial expressions,
            tone, body language, and speech analysis — empowering fair, data-driven hiring.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Load data & model ─────────────────────────────────────────────────
    df = generate_sample_dataset(1000)
    model, scaler, le, feature_cols, accuracy, report, cm, roc = get_trained_model(df)

    # ── Sidebar inputs ────────────────────────────────────────────────────
    user_input = build_sidebar()

    # ── Top KPI row ───────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("🎯 Model Accuracy", f"{accuracy * 100:.1f}%")
    with k2:
        st.metric("📊 Training Samples", "800")
    with k3:
        st.metric("🧪 Test Samples", "200")
    with k4:
        auc_text = f"{roc:.3f}" if roc else "N/A"
        st.metric("📈 ROC-AUC Score", auc_text)

    st.markdown("---")

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯  Prediction",
        "📊  Model Analytics",
        "📁  Dataset Explorer",
        "ℹ️  About"
    ])

    # ══════════════════════════════════════════
    # TAB 1 — PREDICTION
    # ══════════════════════════════════════════
    with tab1:
        st.markdown('<div class="section-header">Candidate Evaluation</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-box">Adjust the sliders in the sidebar to reflect the candidate\'s interview metrics, then click <strong>Predict Performance</strong> to generate the AI-powered assessment.</div>', unsafe_allow_html=True)

        if st.button("🚀  Predict Performance", use_container_width=True):
            try:
                label, prob_dict, perf_score = predict_candidate(
                    model, scaler, le, feature_cols, user_input
                )
                css_cls = LABEL_CSS_CLASS.get(label, "average")
                color   = LABEL_COLOR.get(label, ACCENT)
                emoji   = LABEL_EMOJI.get(label, "")

                # Score badge
                st.markdown(f"""
                <div class="score-badge {css_cls}">
                    <div class="score-number" style="color:{color};">{perf_score}</div>
                    <div class="score-label" style="color:{color};">{emoji} {label}</div>
                    <div style="color:#7bafd4; font-size:0.85rem; margin-top:0.5rem;">
                        Performance Score out of 100
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Two column charts
                col1, col2 = st.columns(2)
                with col1:
                    st.pyplot(plot_radar_chart(user_input))
                with col2:
                    st.pyplot(plot_probability_bar(prob_dict))

                # Probability breakdown table
                st.markdown("**Hiring Decision Breakdown**")
                prob_df = pd.DataFrame({
                    "Category":    list(prob_dict.keys()),
                    "Probability": [f"{v:.1f}%" for v in prob_dict.values()],
                    "Status":      ["✅ Selected" if k == label else "" for k in prob_dict.keys()]
                })
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"⚠️ Prediction error: {e}")

    # ══════════════════════════════════════════
    # TAB 2 — MODEL ANALYTICS
    # ══════════════════════════════════════════
    with tab2:
        st.markdown('<div class="section-header">Model Performance & Insights</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_feature_importance(model, feature_cols))
        with col2:
            st.pyplot(plot_confusion_matrix(cm, list(le.classes_)))

        st.pyplot(plot_score_distribution(df))

        # Classification report table
        st.markdown("**Classification Report**")
        rpt = {k: v for k, v in report.items()
               if k not in ("accuracy", "macro avg", "weighted avg")}
        rpt_df = pd.DataFrame(rpt).T[["precision", "recall", "f1-score", "support"]]
        rpt_df = rpt_df.round(3)
        st.dataframe(rpt_df, use_container_width=True)

    # ══════════════════════════════════════════
    # TAB 3 — DATASET EXPLORER
    # ══════════════════════════════════════════
    with tab3:
        st.markdown('<div class="section-header">Sample Dataset Explorer</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([3, 1])
        with col2:
            filter_label = st.selectbox(
                "Filter by Label",
                ["All"] + list(df["performance_label"].unique())
            )

        view_df = df if filter_label == "All" else df[df["performance_label"] == filter_label]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Records",      len(view_df))
        m2.metric("Avg Score",    f"{view_df['performance_score'].mean():.1f}")
        m3.metric("Max Score",    f"{view_df['performance_score'].max():.1f}")
        m4.metric("Min Score",    f"{view_df['performance_score'].min():.1f}")

        st.dataframe(
            view_df[["performance_score", "performance_label",
                      "eye_contact_score", "confidence_level",
                      "speech_clarity_score", "communication_effectiveness",
                      "interview_duration_min"]].head(50).reset_index(drop=True),
            use_container_width=True
        )

        # Label distribution bar chart
        label_counts = df["performance_label"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(7, 3))
        apply_dark_style(ax2, fig2)
        bar_colors = [
            LABEL_COLOR.get(l, ACCENT) for l in label_counts.index
        ]
        ax2.bar(label_counts.index, label_counts.values,
                color=bar_colors, edgecolor=DARK_BG)
        ax2.set_ylabel("Count", fontsize=9)
        ax2.set_title("Label Distribution", color=TEXT_CLR, fontsize=10)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        st.pyplot(fig2)

    # ══════════════════════════════════════════
    # TAB 4 — ABOUT
    # ══════════════════════════════════════════
    with tab4:
        st.markdown('<div class="section-header">Project Overview</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        <strong>Digital Interview Performance Scoring</strong><br><br>
        This system uses machine learning to evaluate candidate performance in digital interviews
        by analysing <em>facial expressions, tone, body language, and speech quality</em>.
        Computer vision models extract visual cues such as eye contact, confidence level, and
        engagement. NLP techniques assess verbal clarity, sentiment, and communication
        effectiveness. The system produces a performance score that helps HR teams make
        data-driven hiring decisions — enhancing fairness, reducing manual bias, and supporting
        scalable remote recruitment.
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**🛠 Technology Stack**")
            st.markdown("""
            - **Language**: Python 3.10+
            - **Framework**: Streamlit
            - **ML**: scikit-learn (Gradient Boosting)
            - **NLP Features**: Sentiment, Tone, Clarity
            - **Vision Features**: Eye Contact, Posture, Expressions
            - **Viz**: Matplotlib, Seaborn
            """)
        with col2:
            st.markdown("**🏢 Project Details**")
            st.markdown("""
            - **Company**: Brainybeam Info-Tech PVT LTD
            - **Domain**: Data Science & ML with Analytics
            - **Tools**: Jupyter Notebook / JupyterLab
            - **Model**: Gradient Boosting Classifier
            - **Labels**: 4 hiring decision categories
            """)

        st.markdown("**📦 Feature Categories**")
        feat_info = {
            "Feature": ["Eye Contact", "Facial Expression", "Body Language", "Confidence",
                        "Speech Clarity", "Tone Score", "Vocabulary Richness", "Sentiment"],
            "Type": ["Visual"] * 4 + ["Verbal"] * 4,
            "Description": [
                "Gaze consistency & directness during session",
                "Micro-expression analysis (positive/neutral/negative)",
                "Posture, gesture, and movement scoring",
                "Overall self-assurance and decisiveness rating",
                "Pronunciation, fluency, and articulation score",
                "Emotional register and pitch variation",
                "Lexical diversity and sophistication",
                "Positive vs negative emotional content"
            ]
        }
        st.dataframe(pd.DataFrame(feat_info), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()
