
import streamlit as st
import pandas as pd
import joblib
import os

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM PROFESSIONAL CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

.main-title {
    font-size: 34px;
    font-weight: 750;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #f8fafc;
    font-size: 21px;
    font-weight: 650;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #17243a, #162033);
    border: 1px solid #293a55;
    border-radius: 14px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 8px;
}

.metric-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 750;
}

.metric-description {
    color: #94a3b8;
    font-size: 12px;
    margin-top: 5px;
}

.info-card {
    background: #142238;
    border: 1px solid #293a55;
    border-radius: 12px;
    padding: 18px;
    margin-top: 12px;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px;
    font-weight: 650;
    width: 100%;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
    border: none;
}

div[data-testid="stForm"] {
    background: #111c2f;
    padding: 22px;
    border: 1px solid #293a55;
    border-radius: 14px;
}

div[data-testid="stMetric"] {
    background: #142238;
    padding: 16px;
    border: 1px solid #293a55;
    border-radius: 12px;
}

hr {
    border-color: #293a55;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD SAVED MODEL
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "churn_model.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR, "models", "feature_columns.pkl"
)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)
    return model, features


try:
    model, feature_columns = load_model()

except FileNotFoundError:
    st.error(
        "Model files not found. Please save churn_model.pkl "
        "and feature_columns.pkl inside the models folder."
    )
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown("## 📊 ChurnIQ")

st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "About Project"]
)

st.sidebar.divider()

st.sidebar.markdown("### MODEL INFORMATION")
st.sidebar.markdown("**Algorithm:** XGBoost")
st.sidebar.markdown("**Task:** Binary Classification")
st.sidebar.markdown("**Target:** Customer Churn")

st.sidebar.divider()

st.sidebar.caption(
    "Developed as an AI/ML Customer Analytics Project"
)


# =====================================================
# DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Customer Churn Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Predict customer attrition, identify risk and '
        'support proactive retention decisions.'
        '</div>',
        unsafe_allow_html=True
    )

    # Top KPI cards
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">PREDICTION ENGINE</div>
            <div class="metric-value">XGBoost</div>
            <div class="metric-description">Machine Learning Model</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">ANALYTICS</div>
            <div class="metric-value">30</div>
            <div class="metric-description">Training Features</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">PREDICTION TYPE</div>
            <div class="metric-value">Churn Risk</div>
            <div class="metric-description">Binary Classification</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="section-title">👤 Customer Profile</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the customer's information to generate "
        "a personalized churn prediction."
    )

    # =================================================
    # CUSTOMER INPUT FORM
    # =================================================

    with st.form("customer_form"):

        st.markdown("#### Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

            senior = st.selectbox(
                "Senior Citizen", [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col2:
            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )

        with col3:
            tenure = st.slider(
                "Tenure (Months)", 0, 72, 12
            )

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

        st.divider()

        st.markdown("#### Services & Subscription")

        col4, col5, col6 = st.columns(3)

        with col4:
            multiple = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        with col5:
            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

        with col6:
            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()

        st.markdown("#### Billing & Payment Details")

        col7, col8 = st.columns(2)

        with col7:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col8:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        col9, col10 = st.columns(2)

        with col9:
            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

        with col10:
            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0,
                step=10.0
            )

        submitted = st.form_submit_button(
            "🔍 Analyze Customer Churn Risk",
            use_container_width=True
        )

    # =================================================
    # PREDICTION
    # =================================================

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        # Encode categorical variables
        customer = pd.get_dummies(
            customer,
            drop_first=True,
            dtype=int
        )

        # Match exact training columns
        customer = customer.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Model prediction
        prediction = int(model.predict(customer)[0])

        probability = float(
            model.predict_proba(customer)[0][1]
        )

        # Risk bands are presentation thresholds,
        # not calibrated business categories.
        if probability < 0.30:
            risk = "Low"
            risk_color = "#22c55e"

        elif probability < 0.60:
            risk = "Medium"
            risk_color = "#f59e0b"

        else:
            risk = "High"
            risk_color = "#ef4444"

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📈 Customer Risk Assessment'
            '</div>',
            unsafe_allow_html=True
        )

        r1, r2, r3 = st.columns(3)

        with r1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.1f}%"
            )

        with r2:
            st.metric(
                "Risk Category",
                risk
            )

        with r3:
            st.metric(
                "Model Prediction",
                "Churn" if prediction == 1 else "No Churn"
            )

        st.markdown(
            f"""
            <div class="info-card">
                <div style="color:#94a3b8;font-size:13px;">
                    CUSTOMER RISK LEVEL
                </div>
                <div style="font-size:26px;font-weight:750;
                            color:{risk_color};">
                    {risk.upper()} RISK
                </div>
                <div style="color:#94a3b8;font-size:13px;">
                    Model-estimated probability of churn:
                    {probability * 100:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("### Churn Probability Indicator")

        st.progress(probability)

        st.caption(
            "Risk bands: Low below 30%, Medium 30–60%, "
            "High 60% or above. These are illustrative "
            "dashboard thresholds."
        )

        # =================================================
        # RETENTION RECOMMENDATIONS
        # =================================================

        st.markdown(
            '<div class="section-title">'
            '💡 Retention Recommendations'
            '</div>',
            unsafe_allow_html=True
        )

        if prediction == 1:

            st.warning(
                "The model predicts that this customer may churn. "
                "Consider proactive retention measures."
            )

            recommendations = []

            if contract == "Month-to-month":
                recommendations.append(
                    "Offer an attractive annual or long-term contract."
                )

            if tenure < 12:
                recommendations.append(
                    "Provide onboarding support and early engagement offers."
                )

            if monthly > 70:
                recommendations.append(
                    "Review the customer's plan and consider a personalized discount."
                )

            if security == "No":
                recommendations.append(
                    "Introduce suitable online security services."
                )

            if support == "No":
                recommendations.append(
                    "Offer additional technical support."
                )

            if payment == "Electronic check":
                recommendations.append(
                    "Offer convenient automatic payment options."
                )

            if not recommendations:
                recommendations.append(
                    "Contact the customer to understand satisfaction "
                    "and identify possible concerns."
                )

            for item in recommendations:
                st.markdown(f"- {item}")

        else:

            st.success(
                "The model predicts that this customer is likely to stay."
            )

            st.markdown("""
            - Continue providing quality customer service.
            - Monitor customer satisfaction.
            - Explore relevant loyalty benefits.
            """)

        st.caption(
            "Recommendations are rule-based suggestions, "
            "not guaranteed interventions."
        )


# =====================================================
# ABOUT PAGE
# =====================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About ChurnIQ</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'An intelligent customer analytics and retention project.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 🎯 Project Objective")

    st.write(
        "Customer churn prediction uses machine learning to identify "
        "customers who may discontinue a service. This project analyzes "
        "telecom customer information and predicts churn risk to support "
        "proactive customer retention."
    )

    st.markdown("### ⚙️ Technology Stack")

    st.markdown("""
    - **Programming:** Python
    - **Data Analysis:** Pandas, NumPy
    - **Visualization:** Matplotlib, Seaborn
    - **Machine Learning:** Scikit-learn, XGBoost
    - **Explainability:** SHAP
    - **Deployment:** Streamlit
    - **Model Persistence:** Joblib
    """)

    st.markdown("### 🧠 Machine Learning Workflow")

    st.markdown("""
    1. Data collection and preprocessing
    2. Exploratory Data Analysis
    3. Feature engineering and encoding
    4. Model training and comparison
    5. XGBoost prediction
    6. Model explainability with SHAP
    7. Interactive prediction dashboard
    """)

    st.markdown("### 📌 Business Value")

    st.write(
        "The application demonstrates how predictive analytics "
        "can help businesses identify potential churners and "
        "prioritize customer retention efforts."
    )

    st.divider()

    st.caption(
        "ChurnIQ | Customer Churn Prediction & Retention System"
    )
