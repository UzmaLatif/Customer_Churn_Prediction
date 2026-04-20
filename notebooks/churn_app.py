import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnGuard · Customer Churn Predictor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    font-size: 13px;
}

.block-container {
    padding-top: 0.5rem !important;
    padding-bottom: 0.5rem !important;
}

/* Background */
.stApp { background: #0a0e1a; color: #e8eaf0; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1525 !important;
    border-right: 1px solid #1e2a45;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 0.4rem !important;
    padding-bottom: 0.4rem !important;
}
[data-testid="stSidebar"] .stSelectbox,
[data-testid="stSidebar"] .stSlider,
[data-testid="stSidebar"] .stNumberInput { margin-bottom: -6px !important; }

/* Header */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00d4ff, #7b61ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0; line-height: 1.1;
}

/* Cards */
.metric-card {
    background: linear-gradient(135deg, #111827, #1a2035);
    border: 1px solid #1e2a45;
    border-radius: 10px;
    padding: 0.5rem 0.7rem;
    text-align: center;
}
.metric-label {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #8892a4;
    margin-bottom: 0.1rem;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #00d4ff;
}

/* Result banners */
.result-churn {
    background: linear-gradient(135deg, #3d0f0f, #5c1a1a);
    border: 1px solid #e53e3e;
    border-radius: 10px;
    padding: 0.5rem 1rem;
    text-align: center;
}
.result-safe {
    background: linear-gradient(135deg, #0d2b1e, #1a4032);
    border: 1px solid #38a169;
    border-radius: 10px;
    padding: 0.5rem 1rem;
    text-align: center;
}
.result-title { font-family: 'Syne', sans-serif; font-size: 1rem; font-weight: 800; margin: 0; }
.result-sub   { font-size: 0.85rem; color: #a0aec0; margin: 0; }

/* Section headers */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #7b61ff;
    border-left: 2px solid #7b61ff;
    padding-left: 0.4rem;
    margin: 0.5rem 0 0.3rem 0;
}

/* Divider */
hr { border-color: #1e2a45 !important; margin: 0.3rem 0 !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00d4ff, #7b61ff) !important;
    color: #0a0e1a !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.78rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.35rem 1rem !important;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* Input labels */
label { color: #c8d0e0 !important; font-size: 0.72rem !important; }

/* Selectbox / number input */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div {
    background-color: #111827 !important;
    border-color: #1e2a45 !important;
    color: #e8eaf0 !important;
    border-radius: 6px !important;
    min-height: 28px !important;
    font-size: 0.75rem !important;
}

/* Slider */
[data-testid="stSlider"] > div > div > div { background: #7b61ff !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0f1525; border-radius: 8px; padding: 3px; gap: 3px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; color: #8892a4; border-radius: 6px;
    font-family: 'Syne', sans-serif; font-weight: 700; font-size: 0.72rem;
    padding: 4px 10px !important;
}
.stTabs [aria-selected="true"] { background: #1e2a45 !important; color: #00d4ff !important; }

/* ── Markdown — READABLE ── */
.stMarkdown p      { font-size: 0.92rem !important; margin: 0.15rem 0 !important; }
.stMarkdown li     { font-size: 0.92rem !important; margin: 0.25rem 0 !important; line-height: 1.6 !important; }
.stMarkdown h3     { font-size: 1.05rem !important; margin: 0.35rem 0 0.2rem 0 !important; }
.stMarkdown strong { font-size: 0.92rem !important; }

/* Alert / info */
.stAlert { padding: 0.3rem 0.6rem !important; font-size: 0.82rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "customer_churn_model.pkl")
    ENC_PATH   = os.path.join(BASE_DIR, "label_encoders.pkl")
    if os.path.exists(MODEL_PATH) and os.path.exists(ENC_PATH):
        with open(MODEL_PATH, "rb") as f:
            model_data = pickle.load(f)
        with open(ENC_PATH, "rb") as f:
            encoders = pickle.load(f)
        model         = model_data["model"] if isinstance(model_data, dict) else model_data
        feature_names = model_data.get("feature_names", None) if isinstance(model_data, dict) else None
        return model, encoders, feature_names
    return None, None, None


def build_input_df(inputs: dict, encoders: dict) -> pd.DataFrame:
    df = pd.DataFrame([inputs])
    for col, enc in encoders.items():
        if col in df.columns:
            df[col] = enc.transform(df[col])
    return df


def risk_level(prob: float):
    if prob >= 0.70:
        return "🔴 High Risk", "#e53e3e"
    elif prob >= 0.40:
        return "🟡 Medium Risk", "#d69e2e"
    else:
        return "🟢 Low Risk", "#38a169"


# ─────────────────────────────────────────────
#  SIDEBAR — inputs
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.2rem;">🛡️ ChurnGuard</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.72rem;color:#8892a4;margin:0 0 4px 0;">Fill in customer details below</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="section-header">👤 Demographics</div>', unsafe_allow_html=True)
    gender         = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
    partner        = st.selectbox("Has Partner", ["Yes", "No"])
    dependents     = st.selectbox("Has Dependents", ["Yes", "No"])

    st.markdown('<div class="section-header">📞 Services</div>', unsafe_allow_html=True)
    phone_service    = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines   = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security  = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup    = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protect   = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support     = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv     = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    st.markdown('<div class="section-header">💳 Billing</div>', unsafe_allow_html=True)
    contract          = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method    = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])

    st.markdown('<div class="section-header">💰 Charges</div>', unsafe_allow_html=True)
    tenure          = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
    total_charges   = st.number_input("Total Charges ($)", min_value=0.0,
                                      value=float(tenure * monthly_charges), step=10.0)

    st.markdown("---")
    predict_btn = st.button("⚡ Predict Churn", use_container_width=True)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
st.markdown('<div class="hero-title">Customer Churn Predictor &nbsp;<span style="font-size:0.8rem;font-weight:400;color:#8892a4;">· Random Forest · ML-powered</span></div>', unsafe_allow_html=True)
st.markdown("---")

model, encoders, feature_names = load_model()

tab1, tab2, tab3 = st.tabs(["🎯  Prediction", "📊  Feature Insights", "ℹ️  About"])

# ── TAB 1 ───────────────────────────────────
with tab1:
    if model is None:
        st.warning("⚠️ No trained model found. Place `customer_churn_model.pkl` and `label_encoders.pkl` in the same folder as this app.")

        @st.cache_resource
        def demo_model():
            cat_cols = ['gender','Partner','Dependents','PhoneService','MultipleLines',
                        'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection',
                        'TechSupport','StreamingTV','StreamingMovies','Contract',
                        'PaperlessBilling','PaymentMethod']
            enc = {}
            for col in cat_cols:
                le = LabelEncoder()
                le.fit(['Yes','No','No phone service','No internet service',
                        'Male','Female','DSL','Fiber optic',
                        'Month-to-month','One year','Two year',
                        'Electronic check','Mailed check',
                        'Bank transfer (automatic)','Credit card (automatic)'])
                enc[col] = le
            rng = np.random.RandomState(42)
            X   = rng.rand(200, 19)
            y   = (X[:, 0] + X[:, 1] > 1.0).astype(int)
            clf = RandomForestClassifier(n_estimators=50, random_state=42)
            clf.fit(X, y)
            return clf, enc

        model, encoders = demo_model()

    raw_input = {
        'gender': gender, 'SeniorCitizen': senior_citizen,
        'Partner': partner, 'Dependents': dependents,
        'tenure': tenure, 'PhoneService': phone_service,
        'MultipleLines': multiple_lines, 'InternetService': internet_service,
        'OnlineSecurity': online_security, 'OnlineBackup': online_backup,
        'DeviceProtection': device_protect, 'TechSupport': tech_support,
        'StreamingTV': streaming_tv, 'StreamingMovies': streaming_movies,
        'Contract': contract, 'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges, 'TotalCharges': total_charges,
    }

    # Summary cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Monthly Charges</div><div class="metric-value">${monthly_charges:.0f}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Tenure</div><div class="metric-value">{tenure} mo</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Contract</div><div class="metric-value" style="font-size:0.9rem;padding-top:0.2rem">{contract}</div></div>', unsafe_allow_html=True)

    if predict_btn:
        input_df = build_input_df(raw_input, encoders)
        input_df = input_df.drop(columns=['customerID'], errors='ignore')
        if feature_names:
            for c in feature_names:
                if c not in input_df.columns:
                    input_df[c] = 0
            input_df = input_df[feature_names]

        prediction  = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        churn_prob  = probability[1]
        safe_prob   = probability[0]
        risk_label, risk_color = risk_level(churn_prob)

        if prediction == 1:
            st.markdown(f"""
            <div class="result-churn">
                <div class="result-title" style="color:#fc8181;">⚠️ Likely to Churn</div>
                <div class="result-sub">Churn probability: <strong style="color:#fc8181;">{churn_prob*100:.1f}%</strong> &nbsp;|&nbsp; Risk: <strong style="color:{risk_color};">{risk_label}</strong></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-safe">
                <div class="result-title" style="color:#68d391;">✅ Likely to Stay</div>
                <div class="result-sub">Churn probability: <strong style="color:#fc8181;">{churn_prob*100:.1f}%</strong> &nbsp;|&nbsp; Risk: <strong style="color:{risk_color};">{risk_label}</strong></div>
            </div>""", unsafe_allow_html=True)

        # Probability bar
        fig, ax = plt.subplots(figsize=(7, 0.9))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#111827')
        ax.barh(["Stay", "Churn"], [safe_prob, churn_prob],
                color=["#38a169", "#e53e3e"], height=0.5, edgecolor='none')
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.tick_params(colors='#8892a4', labelsize=9)
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color='#1e2a45', linestyle='--', linewidth=1)
        st.pyplot(fig, use_container_width=True)

        # Retention tips
        st.markdown('<div class="section-header">💡 Retention Recommendations</div>', unsafe_allow_html=True)
        tips = []
        if contract == "Month-to-month":
            tips.append("📋 Offer a discount to switch to a 1- or 2-year contract.")
        if tenure < 12:
            tips.append("🎁 New customer — enroll in a loyalty/onboarding rewards program.")
        if monthly_charges > 80:
            tips.append("💸 High monthly charges — review plan for a better-value bundle.")
        if internet_service == "Fiber optic" and tech_support == "No":
            tips.append("🔧 Fiber optic users without tech support churn more — offer a free trial.")
        if payment_method == "Electronic check":
            tips.append("🏦 Electronic check users churn more — incentivize auto-pay setup.")
        if not tips:
            tips.append("✅ Customer profile looks healthy. Maintain regular engagement.")
        for t in tips:
            st.markdown(f"- {t}")

# ── TAB 2 ───────────────────────────────────
with tab2:
    st.markdown("### Feature Importance")
    if model is not None and hasattr(model, 'feature_importances_'):
        names = feature_names if feature_names else [
            'gender','SeniorCitizen','Partner','Dependents','tenure',
            'PhoneService','MultipleLines','InternetService','OnlineSecurity',
            'OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
            'StreamingMovies','Contract','PaperlessBilling','PaymentMethod',
            'MonthlyCharges','TotalCharges'
        ]
        importances = model.feature_importances_
        fi = pd.Series(importances, index=names[:len(importances)]).sort_values(ascending=True)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        fig2.patch.set_facecolor('#111827')
        ax2.set_facecolor('#111827')
        colors = ['#7b61ff' if v < fi.max() * 0.6 else '#00d4ff' for v in fi.values]
        ax2.barh(fi.index, fi.values, color=colors, edgecolor='none', height=0.6)
        ax2.set_xlabel("Importance", color='#8892a4', fontsize=9)
        for spine in ax2.spines.values(): spine.set_visible(False)
        ax2.tick_params(colors='#8892a4', labelsize=8)
        st.pyplot(fig2, use_container_width=True)
        st.caption("Cyan bars = highest influence on predictions.")
    else:
        st.info("Feature importance available once your trained model is loaded.")

    st.markdown("### Key Business Insights")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
**High-churn indicators:**
- Month-to-month contracts
- Tenure < 12 months
- Electronic check payment
- Fiber optic without tech support
- High monthly charges (> $80)
        """)
    with col_b:
        st.markdown("""
**Retention levers:**
- Annual/biennial contracts
- Auto-pay enrollment
- Tech support bundling
- Loyalty rewards at 6-month mark
- Personalised plan reviews
        """)

# ── TAB 3 ───────────────────────────────────
with tab3:
    st.markdown("""
### 🛡️ ChurnGuard — About

**ChurnGuard** is an ML-powered customer churn prediction tool.

| Component | Detail |
|---|---|
| Model | Random Forest Classifier |
| Imbalance handling | SMOTE (oversampling) |
| Encoding | Label Encoding (pickle) |
| Framework | Streamlit |
| Language | Python 3.x |

### How to use
1. Place `customer_churn_model.pkl` and `label_encoders.pkl` in the same folder
2. Run: `streamlit run churn_app.py`
3. Fill in customer details in the sidebar
4. Click **⚡ Predict Churn**

### Next steps
- SHAP explainability per prediction
- Bulk CSV upload for batch scoring
- Historical prediction log (SQLite)
- AUC-ROC curve in insights tab
    """)
