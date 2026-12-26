
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "feature_columns.pkl")
DATA_PATH = os.path.join(
    BASE_DIR, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# =========================================================
# 2. PREMIUM DARK THEME
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #080D19;
    color: #E8EEF9;
}

[data-testid="stHeader"] {
    background: rgba(8, 13, 25, 0.95);
}

[data-testid="stSidebar"] {
    background: #0D1526;
    border-right: 1px solid #1E2B42;
}

[data-testid="stSidebar"] * {
    color: #DCE6F5;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #F4F7FC !important;
    letter-spacing: -0.5px;
}

p, label, .stCaption {
    color: #9AAAC2;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #14233B, #101B2E);
    border: 1px solid #263B5B;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.15);
}

[data-testid="stMetricLabel"] {
    color: #9EADC5 !important;
}

[data-testid="stMetricValue"] {
    color: #F4F7FC !important;
    font-weight: 700;
}

[data-testid="stMetricDelta"] {
    color: #27D69A !important;
}

div[data-testid="stForm"] {
    background: #111D31;
    border: 1px solid #263B5B;
    border-radius: 16px;
    padding: 22px;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2878F0, #635BFF);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.3rem;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border: 1px solid #76A9FF;
    box-shadow: 0 0 18px rgba(52, 123, 255, 0.3);
    color: white;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #17253B;
    border-color: #344866;
    border-radius: 9px;
}

input, textarea {
    color: #F4F7FC !important;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #2684FF, #7167FF);
}

hr {
    border-color: #253650;
}

.churniq-brand {
    font-size: 27px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -1px;
}

.churniq-subtitle {
    color: #8497B5;
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.section-label {
    color: #8EA4C5;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.hero-card {
    background: linear-gradient(115deg, #142C4B, #182044);
    border: 1px solid #2D4D78;
    border-radius: 18px;
    padding: 25px 28px;
    margin-bottom: 24px;
}

.hero-card h2 {
    margin: 0;
    font-size: 27px;
}

.hero-card p {
    margin-bottom: 0;
    color: #A9BCD8;
}

.info-card {
    background: #111D31;
    border: 1px solid #263B5B;
    border-radius: 15px;
    padding: 20px;
    height: 100%;
}

.info-card h3 {
    margin-top: 0;
    font-size: 17px;
}

.info-card p {
    color: #A0B0C8;
    font-size: 14px;
}

.risk-low {
    color: #28D99A;
    font-weight: 800;
    font-size: 25px;
}

.risk-medium {
    color: #FFC45C;
    font-weight: 800;
    font-size: 25px;
}

.risk-high {
    color: #FF6B78;
    font-weight: 800;
    font-size: 25px;
}

.small-note {
    font-size: 12px;
    color: #8497B5;
}

[data-testid="stPlotlyChart"] {
    background: #111D31;
    border: 1px solid #263B5B;
    border-radius: 15px;
    padding: 8px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL, FEATURES AND DATA
# =========================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)
    return model, features


@st.cache_data
def load_dataset():
    data = pd.read_csv(DATA_PATH)

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    ).fillna(0)

    return data


model = None
feature_columns = None
model_error = None

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("churn_model.pkl was not found in models/.")
    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError("feature_columns.pkl was not found in models/.")

    model, feature_columns = load_model()

except Exception as e:
    model_error = str(e)


df = None
data_error = None

try:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Dataset CSV was not found in data/.")
    df = load_dataset()

except Exception as e:
    data_error = str(e)


# =========================================================
# 4. COMMON HELPERS
# =========================================================

def money(value):
    return f"₹{value:,.0f}"


def plot_theme(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#B9C7DB"
        ),
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=-0.2
        )
    )

    fig.update_xaxes(
        gridcolor="#263650",
        zerolinecolor="#263650"
    )

    fig.update_yaxes(
        gridcolor="#263650",
        zerolinecolor="#263650"
    )

    return fig


def make_customer_features(customer):
    """
    Reproduce the training-time one-hot encoding.

    Explicit categorical levels are important here:
    encoding a single customer without them can produce
    incorrect dummy columns.
    """

    category_levels = {
        "gender": ["Female", "Male"],
        "Partner": ["No", "Yes"],
        "Dependents": ["No", "Yes"],
        "PhoneService": ["No", "Yes"],
        "MultipleLines": ["No", "No phone service", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "No internet service", "Yes"],
        "OnlineBackup": ["No", "No internet service", "Yes"],
        "DeviceProtection": ["No", "No internet service", "Yes"],
        "TechSupport": ["No", "No internet service", "Yes"],
        "StreamingTV": ["No", "No internet service", "Yes"],
        "StreamingMovies": ["No", "No internet service", "Yes"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["No", "Yes"],
        "PaymentMethod": [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check"
        ]
    }

    row = pd.DataFrame([customer])

    for column, categories in category_levels.items():
        row[column] = pd.Categorical(
            row[column],
            categories=categories
        )

    encoded = pd.get_dummies(
        row,
        columns=list(category_levels.keys()),
        drop_first=True,
        dtype=int
    )

    encoded = encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return encoded


def get_risk(probability):
    if probability < 0.30:
        return "Low", "risk-low", "#28D99A"
    elif probability < 0.60:
        return "Medium", "risk-medium", "#FFC45C"
    else:
        return "High", "risk-high", "#FF6B78"


def get_recommendations(customer, probability):
    recommendations = []

    if probability >= 0.60:
        recommendations.append(
            "Prioritize this customer for a retention outreach campaign."
        )
    elif probability >= 0.30:
        recommendations.append(
            "Monitor customer satisfaction and engagement regularly."
        )
    else:
        recommendations.append(
            "Continue providing consistent customer service."
        )

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            "Consider offering an annual contract with suitable benefits."
        )

    if customer["tenure"] <= 12:
        recommendations.append(
            "Provide onboarding support and early-stage engagement."
        )

    if customer["MonthlyCharges"] >= 70:
        recommendations.append(
            "Review pricing and communicate the value of the service plan."
        )

    if customer["OnlineSecurity"] == "No":
        recommendations.append(
            "Consider offering an Online Security package."
        )

    if customer["TechSupport"] == "No":
        recommendations.append(
            "Offer technical support options to improve customer experience."
        )

    if customer["PaymentMethod"] == "Electronic check":
        recommendations.append(
            "Consider encouraging automatic payment methods."
        )

    return recommendations


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(
        '<div class="churniq-brand">📊 ChurnIQ</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="churniq-subtitle">Customer Intelligence Platform</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Choose a page",
        [
            "Overview",
            "Analytics",
            "Predict Customer",
            "Model Insights",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### MODEL INFORMATION")

    st.markdown("**Algorithm:** XGBoost")
    st.markdown("**Task:** Binary Classification")
    st.markdown("**Target:** Customer Churn")

    st.markdown("---")

    st.caption("Developed as an AI/ML Customer Analytics Project")


# =========================================================
# 6. APP HEADER
# =========================================================

st.markdown(
    """
    <div class="hero-card">
        <div class="section-label">CUSTOMER INTELLIGENCE / AI ANALYTICS</div>
        <h2>Welcome to ChurnIQ</h2>
        <p>Understand customer behaviour. Predict churn. Make smarter retention decisions.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 7. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown("## Business Overview")
    st.caption("A snapshot of customer retention and churn patterns.")

    if df is None:
        st.error(f"Dataset could not be loaded: {data_error}")

    else:
        total_customers = len(df)
        churned = int((df["Churn"] == "Yes").sum())
        retained = int((df["Churn"] == "No").sum())
        churn_rate = churned / total_customers * 100
        avg_monthly = df["MonthlyCharges"].mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Customers", f"{total_customers:,}")
        c2.metric("Churned Customers", f"{churned:,}")
        c3.metric("Retention Rate", f"{100 - churn_rate:.1f}%")
        c4.metric("Average Monthly Charges", money(avg_monthly))

        st.markdown("---")

        left, right = st.columns(2)

        with left:
            st.markdown("### Churn Distribution")

            counts = (
                df["Churn"]
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Customers")
            )

            fig = px.pie(
                counts,
                names="Status",
                values="Customers",
                hole=0.68,
                color="Status",
                color_discrete_map={
                    "No": "#2878F0",
                    "Yes": "#FF647C"
                }
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            st.plotly_chart(
                plot_theme(fig, 350),
                use_container_width=True
            )

        with right:
            st.markdown("### Churn by Contract")

            contract_counts = (
                df.groupby(["Contract", "Churn"])
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                contract_counts,
                x="Contract",
                y="Customers",
                color="Churn",
                barmode="group",
                color_discrete_map={
                    "No": "#2878F0",
                    "Yes": "#FF647C"
                }
            )

            st.plotly_chart(
                plot_theme(fig, 350),
                use_container_width=True
            )

        st.markdown("### Key Business Insights")

        a, b, c = st.columns(3)

        with a:
            st.markdown("""
            <div class="info-card">
                <h3>Customer Retention</h3>
                <p>Track the proportion of customers who continue using the service.</p>
            </div>
            """, unsafe_allow_html=True)

        with b:
            st.markdown("""
            <div class="info-card">
                <h3>Churn Monitoring</h3>
                <p>Identify customer segments that show higher churn patterns.</p>
            </div>
            """, unsafe_allow_html=True)

        with c:
            st.markdown("""
            <div class="info-card">
                <h3>Retention Strategy</h3>
                <p>Use model predictions to support proactive customer engagement.</p>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 8. ANALYTICS PAGE
# =========================================================

elif page == "Analytics":

    st.markdown("## Customer Analytics")
    st.caption("Explore customer behaviour through interactive visualizations.")

    if df is None:
        st.error(f"Dataset could not be loaded: {data_error}")

    else:

        total = len(df)
        churned = int((df["Churn"] == "Yes").sum())
        churn_rate = churned / total * 100

        c1, c2, c3 = st.columns(3)

        c1.metric("Customers Analysed", f"{total:,}")
        c2.metric("Churned Customers", f"{churned:,}")
        c3.metric("Overall Churn Rate", f"{churn_rate:.2f}%")

        st.markdown("---")

        # Chart 1: Churn by contract
        st.markdown("### 01 / Churn Rate by Contract")

        contract_rate = (
            df.groupby("Contract")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="Churn Rate")
        )

        fig1 = px.bar(
            contract_rate,
            x="Contract",
            y="Churn Rate",
            color="Churn Rate",
            color_continuous_scale=["#2878F0", "#FF647C"],
            text_auto=".1f"
        )
        fig1.update_traces(
            texttemplate="%{y:.1f}%",
            textposition="outside"
        )

        st.plotly_chart(
            plot_theme(fig1, 380),
            use_container_width=True
        )

        # Chart 2: Tenure distribution
        st.markdown("### 02 / Customer Tenure Distribution")

        fig2 = px.histogram(
            df,
            x="tenure",
            color="Churn",
            nbins=30,
            barmode="overlay",
            opacity=0.8,
            color_discrete_map={
                "No": "#2878F0",
                "Yes": "#FF647C"
            },
            labels={
                "tenure": "Tenure (Months)",
                "count": "Number of Customers"
            }
        )

        st.plotly_chart(
            plot_theme(fig2, 380),
            use_container_width=True
        )

        # Chart 3: Monthly charges
        st.markdown("### 03 / Monthly Charges vs Churn")

        fig3 = px.box(
            df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            points="outliers",
            color_discrete_map={
                "No": "#2878F0",
                "Yes": "#FF647C"
            }
        )

        st.plotly_chart(
            plot_theme(fig3, 380),
            use_container_width=True
        )

        # Chart 4: Internet service
        st.markdown("### 04 / Churn by Internet Service")

        internet_data = (
            df.groupby(["InternetService", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig4 = px.bar(
            internet_data,
            x="InternetService",
            y="Customers",
            color="Churn",
            barmode="group",
            color_discrete_map={
                "No": "#2878F0",
                "Yes": "#FF647C"
            }
        )

        st.plotly_chart(
            plot_theme(fig4, 380),
            use_container_width=True
        )

        # Chart 5: Payment method
        st.markdown("### 05 / Churn by Payment Method")

        payment_rate = (
            df.groupby("PaymentMethod")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="Churn Rate")
            .sort_values("Churn Rate", ascending=True)
        )

        fig5 = px.bar(
            payment_rate,
            x="Churn Rate",
            y="PaymentMethod",
            orientation="h",
            color="Churn Rate",
            color_continuous_scale=["#2878F0", "#FF647C"],
            text_auto=".1f"
        )

        fig5.update_layout(yaxis_title="")

        st.plotly_chart(
            plot_theme(fig5, 420),
            use_container_width=True
        )

        st.caption(
            "All analytics charts are calculated from the uploaded Telco Customer Churn dataset. "
            "These are descriptive statistics, not causal conclusions."
        )


# =========================================================
# 9. PREDICT CUSTOMER PAGE
# =========================================================

elif page == "Predict Customer":

    st.markdown("## Customer Churn Prediction")
    st.caption("Enter customer details to estimate their churn probability.")

    if model is None:
        st.error(f"Model could not be loaded: {model_error}")

    else:

        with st.form("customer_prediction_form"):

            st.markdown("### Personal Information")

            c1, c2, c3 = st.columns(3)

            with c1:
                gender = st.selectbox(
                    "Gender", ["Female", "Male"]
                )

            with c2:
                senior = st.selectbox(
                    "Senior Citizen", [0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )

            with c3:
                partner = st.selectbox(
                    "Has Partner?", ["Yes", "No"]
                )

            c1, c2, c3 = st.columns(3)

            with c1:
                dependents = st.selectbox(
                    "Has Dependents?", ["Yes", "No"]
                )

            with c2:
                tenure = st.number_input(
                    "Tenure (Months)", 0, 72, 12
                )

            with c3:
                phone = st.selectbox(
                    "Phone Service", ["Yes", "No"]
                )

            st.markdown("---")
            st.markdown("### Services")

            c1, c2 = st.columns(2)

            with c1:
                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    ["No", "Yes", "No phone service"]
                )

                internet = st.selectbox(
                    "Internet Service",
                    ["DSL", "Fiber optic", "No"]
                )

                online_security = st.selectbox(
                    "Online Security",
                    ["Yes", "No", "No internet service"]
                )

                online_backup = st.selectbox(
                    "Online Backup",
                    ["Yes", "No", "No internet service"]
                )

                device_protection = st.selectbox(
                    "Device Protection",
                    ["Yes", "No", "No internet service"]
                )

            with c2:
                tech_support = st.selectbox(
                    "Tech Support",
                    ["Yes", "No", "No internet service"]
                )

                streaming_tv = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No", "No internet service"]
                )

                streaming_movies = st.selectbox(
                    "Streaming Movies",
                    ["Yes", "No", "No internet service"]
                )

                contract = st.selectbox(
                    "Contract",
                    ["Month-to-month", "One year", "Two year"]
                )

                paperless = st.selectbox(
                    "Paperless Billing", ["Yes", "No"]
                )

            st.markdown("---")
            st.markdown("### Billing Information")

            c1, c2, c3 = st.columns(3)

            with c1:
                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )

            with c2:
                monthly_charges = st.number_input(
                    "Monthly Charges ($)",
                    min_value=0.0,
                    max_value=200.0,
                    value=70.0,
                    step=1.0
                )

            with c3:
                total_charges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    value=840.0,
                    step=10.0
                )

            submitted = st.form_submit_button(
                "⚡ Predict Churn",
                use_container_width=True
            )

        if submitted:

            customer = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }

            try:
                input_data = make_customer_features(customer)

                prediction = int(model.predict(input_data)[0])

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_data)[0]
                    classes = list(model.classes_)

                    positive_index = classes.index(1)
                    probability = float(probabilities[positive_index])

                else:
                    st.error(
                        "This model does not support probability predictions."
                    )
                    st.stop()

                risk, risk_class, risk_color = get_risk(probability)

                st.markdown("---")
                st.markdown("## Prediction Results")

                r1, r2, r3 = st.columns(3)

                r1.metric(
                    "Churn Probability",
                    f"{probability * 100:.1f}%"
                )

                r2.metric(
                    "Risk Category",
                    risk
                )

                r3.metric(
                    "Model Prediction",
                    "Churn" if prediction == 1 else "No Churn"
                )

                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="section-label">CUSTOMER RISK LEVEL</div>
                        <div class="{risk_class}">{risk.upper()} RISK</div>
                        <p>Model-estimated probability of churn: {probability * 100:.1f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("### Churn Probability Indicator")

                st.progress(probability)

                st.caption(
                    "Dashboard risk bands: Low below 30%, "
                    "Medium 30–60%, High 60% or above. "
                    "These are illustrative thresholds, not calibrated business cutoffs."
                )

                # Probability gauge
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%"},
                        title={"text": "Estimated Churn Probability"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#3987FF"},
                            "bgcolor": "#17253B",
                            "steps": [
                                {"range": [0, 30], "color": "#164C43"},
                                {"range": [30, 60], "color": "#695020"},
                                {"range": [60, 100], "color": "#652B3B"}
                            ]
                        }
                    )
                )

                st.plotly_chart(
                    plot_theme(gauge, 300),
                    use_container_width=True
                )

                st.markdown("### Retention Recommendations")

                recommendations = get_recommendations(
                    customer, probability
                )

                for recommendation in recommendations:
                    st.markdown(f"- {recommendation}")

                st.caption(
                    "Recommendations are rule-based suggestions, "
                    "not guaranteed interventions."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# =========================================================
# 10. MODEL INSIGHTS PAGE
# =========================================================

elif page == "Model Insights":

    st.markdown("## Model Insights")
    st.caption("Understand the features used by your trained XGBoost model.")

    if model is None:
        st.error(f"Model could not be loaded: {model_error}")

    else:

        st.markdown("### Model Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("Algorithm", "XGBoost")
        c2.metric("Input Features", len(feature_columns))
        c3.metric("Task", "Binary Classification")

        if hasattr(model, "feature_importances_"):

            importance = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": model.feature_importances_
            }).sort_values(
                "Importance", ascending=False
            ).head(15)

            st.markdown("---")
            st.markdown("### Top 15 Important Features")

            fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=["#2878F0", "#8B70FF"]
            )

            fig.update_layout(yaxis_title="")

            st.plotly_chart(
                plot_theme(fig, 550),
                use_container_width=True
            )

            st.caption(
                "Feature importance reflects the model's learned contribution "
                "scores. It does not establish causation."
            )

        else:
            st.info(
                "Feature importance is not available for this model."
            )

        st.markdown("### How the Model Works")

        st.markdown("""
        1. Customer details are collected through the prediction form.
        2. Categorical variables are one-hot encoded.
        3. Input columns are aligned with the training feature columns.
        4. The trained XGBoost classifier generates a prediction.
        5. The application displays churn probability and retention suggestions.
        """)


# =========================================================
# 11. ABOUT PROJECT PAGE
# =========================================================

elif page == "About Project":

    st.markdown("## About ChurnIQ")

    st.markdown("""
    <div class="hero-card">
        <div class="section-label">PROJECT OVERVIEW</div>
        <h2>Customer Churn Prediction & Retention System</h2>
        <p>
            An end-to-end machine learning application designed to estimate
            customer churn probability and support customer retention decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Objective")

    st.write("""
    Customer churn occurs when customers stop using a company's products
    or services. This project uses supervised machine learning to identify
    customers who may be at risk of leaving.
    """)

    st.markdown("### Technology Stack")

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="info-card">
            <h3>Python</h3>
            <p>Data processing and application logic.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>Scikit-learn & XGBoost</h3>
            <p>Machine learning and classification.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="info-card">
            <h3>Streamlit & Plotly</h3>
            <p>Interactive dashboard and data visualization.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Machine Learning Workflow")

    st.markdown("""
    - Data collection and preprocessing
    - Exploratory Data Analysis
    - Categorical encoding and train-test split
    - Model training and comparison
    - XGBoost model selection
    - Model saving and Streamlit deployment
    """)

    st.markdown("---")
    st.caption("ChurnIQ | AI/ML Customer Analytics Project")
