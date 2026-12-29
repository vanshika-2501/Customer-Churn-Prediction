import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIGURATION #
# =========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Retention Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "feature_columns.pkl")
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 3px;
}

.subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f1f5f9;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #17243b, #111c30);
    border: 1px solid #263b5b;
    padding: 20px;
    border-radius: 14px;
    min-height: 115px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 10px;
}

.metric-value {
    font-size: 29px;
    font-weight: 800;
    color: #f8fafc;
}

.metric-note {
    color: #60a5fa;
    font-size: 12px;
    margin-top: 5px;
}

.info-card {
    background: #142138;
    border: 1px solid #263b5b;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #f8fafc;
    margin-top: 0;
}

.info-card p {
    color: #a8b7cc;
    font-size: 14px;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #142138;
    border: 1px solid #263b5b;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

hr {
    border-color: #263449;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL, FEATURES AND DATA
# =========================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)
    return model, feature_columns


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"], errors="coerce"
        ).fillna(0)

    return df


# Check required files
missing_files = []

for path in [MODEL_PATH, FEATURE_PATH, DATA_PATH]:
    if not os.path.exists(path):
        missing_files.append(path)

if missing_files:
    st.error("Some required project files are missing:")
    for file in missing_files:
        st.write(f"- `{file}`")

    st.info(
        "Check that your model, feature columns and dataset "
        "are saved in the correct project folders."
    )
    st.stop()


try:
    model, feature_columns = load_model()
    df = load_data()

except Exception as error:
    st.error(f"Could not load the project files: {error}")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("# 📊 ChurnIQ")
    st.caption("Customer Retention Intelligence")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Analytics",
            "Predict Customer",
            "Model Insights",
            "About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### 🤖 ML Model")
    st.success("XGBoost Model Loaded")

    st.markdown("### 📁 Dataset")
    st.caption(f"{len(df):,} customer records")

    st.markdown("---")
    st.caption("Built with Python • Streamlit • XGBoost")


# =========================================================
# COMMON CALCULATIONS
# =========================================================

total_customers = len(df)

if "Churn" in df.columns:
    churn_count = (df["Churn"] == "Yes").sum()
    retained_count = (df["Churn"] == "No").sum()
    churn_rate = (
        churn_count / total_customers * 100
        if total_customers > 0 else 0
    )
else:
    churn_count = 0
    retained_count = 0
    churn_rate = 0


# =========================================================
# OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown(
        '<div class="main-title">Customer Retention Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Monitor customer behaviour, understand churn patterns '
        'and explore retention opportunities.'
        '</div>',
        unsafe_allow_html=True
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">TOTAL CUSTOMERS</div>
                <div class="metric-value">{total_customers:,}</div>
                <div class="metric-note">Customer records</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">CHURNED CUSTOMERS</div>
                <div class="metric-value">{churn_count:,}</div>
                <div class="metric-note">Customers who left</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">RETAINED CUSTOMERS</div>
                <div class="metric-value">{retained_count:,}</div>
                <div class="metric-note">Customers staying</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">CHURN RATE</div>
                <div class="metric-value">{churn_rate:.1f}%</div>
                <div class="metric-note">Overall churn percentage</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown(
        '<div class="section-title">Customer Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        churn_data = pd.DataFrame({
            "Customer Status": ["Retained", "Churned"],
            "Customers": [retained_count, churn_count]
        })

        fig = px.pie(
            churn_data,
            names="Customer Status",
            values="Customers",
            hole=0.65,
            color="Customer Status",
            color_discrete_map={
                "Retained": "#3b82f6",
                "Churned": "#f97373"
            }
        )

        fig.update_layout(
            title="Customer Churn Distribution",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            font_color="#e2e8f0",
            legend_title_text=""
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "Contract" in df.columns:
            contract_data = (
                df.groupby(["Contract", "Churn"])
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                contract_data,
                x="Contract",
                y="Customers",
                color="Churn",
                barmode="group",
                color_discrete_map={
                    "Yes": "#f97373",
                    "No": "#3b82f6"
                },
                title="Churn by Contract Type"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e2e8f0",
                xaxis_title="Contract Type",
                yaxis_title="Number of Customers"
            )

            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Key Observations</div>',
        unsafe_allow_html=True
    )

    obs1, obs2, obs3 = st.columns(3)

    with obs1:
        st.markdown("""
        <div class="info-card">
            <h4>📉 Customer Churn</h4>
            <p>Monitor the percentage of customers leaving
            the service to identify retention challenges.</p>
        </div>
        """, unsafe_allow_html=True)

    with obs2:
        st.markdown("""
        <div class="info-card">
            <h4>📄 Contract Behaviour</h4>
            <p>Compare churn across contract types to
            understand customer commitment patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with obs3:
        st.markdown("""
        <div class="info-card">
            <h4>🎯 Predictive Analytics</h4>
            <p>Use the trained machine learning model
            to estimate individual customer churn risk.</p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# ANALYTICS PAGE
# =========================================================

elif page == "Analytics":

    st.markdown(
        '<div class="main-title">Customer Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore the factors associated with customer churn.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        if "tenure" in df.columns:
            fig = px.histogram(
                df,
                x="tenure",
                color="Churn",
                nbins=30,
                barmode="overlay",
                opacity=0.8,
                color_discrete_map={
                    "Yes": "#f97373",
                    "No": "#3b82f6"
                },
                title="Churn by Customer Tenure"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e2e8f0",
                xaxis_title="Tenure (Months)",
                yaxis_title="Number of Customers"
            )

            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "MonthlyCharges" in df.columns:
            fig = px.box(
                df,
                x="Churn",
                y="MonthlyCharges",
                color="Churn",
                color_discrete_map={
                    "Yes": "#f97373",
                    "No": "#3b82f6"
                },
                title="Monthly Charges vs Churn"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e2e8f0"
            )

            st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        if "InternetService" in df.columns:
            internet_data = (
                df.groupby(["InternetService", "Churn"])
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                internet_data,
                x="InternetService",
                y="Customers",
                color="Churn",
                barmode="group",
                color_discrete_map={
                    "Yes": "#f97373",
                    "No": "#3b82f6"
                },
                title="Churn by Internet Service"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e2e8f0"
            )

            st.plotly_chart(fig, use_container_width=True)

    with col4:
        if "PaymentMethod" in df.columns:
            payment_data = (
                df.groupby(["PaymentMethod", "Churn"])
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                payment_data,
                x="PaymentMethod",
                y="Customers",
                color="Churn",
                barmode="group",
                color_discrete_map={
                    "Yes": "#f97373",
                    "No": "#3b82f6"
                },
                title="Churn by Payment Method"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e2e8f0",
                xaxis_tickangle=-25
            )

            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Explore Dataset")

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# CUSTOMER PREDICTION PAGE
# =========================================================

elif page == "Predict Customer":

    st.markdown(
        '<div class="main-title">Customer Churn Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter customer information to estimate their churn probability.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Customer Information</div>',
        unsafe_allow_html=True
    )

    with st.form("customer_prediction_form"):

        st.markdown("#### 👤 Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

        with col2:
            senior = st.selectbox(
                "Senior Citizen",
                ["No", "Yes"]
            )

        with col3:
            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

        col4, col5, col6 = st.columns(3)

        with col4:
            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

        with col5:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        with col6:
            phone = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

        st.markdown("---")
        st.markdown("#### 🌐 Services Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

        with col2:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        with col3:
            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        col4, col5, col6 = st.columns(3)

        with col4:
            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col5:
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with col6:
            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

        col7, col8 = st.columns(2)

        with col7:
            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

        with col8:
            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.markdown("---")
        st.markdown("#### 💳 Billing Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

        with col2:
            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with col3:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        col4, col5 = st.columns(2)

        with col4:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=1000.0,
                value=70.0,
                step=1.0
            )

        with col5:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=840.0,
                step=10.0
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔍 Predict Customer Churn",
            use_container_width=True
        )

    # -----------------------------------------------------
    # PREDICTION RESULT
    # -----------------------------------------------------

    if submitted:

        input_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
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
        }])

        # Apply the same one-hot encoding used during training.
        input_encoded = pd.get_dummies(
            input_data,
            drop_first=True,
            dtype=int
        )

        # Match the exact feature order used during training.
        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        try:
            prediction = int(model.predict(input_encoded)[0])

            probabilities = model.predict_proba(input_encoded)[0]

            # Find the probability corresponding to class 1.
            class_list = list(model.classes_)
            churn_index = class_list.index(1)
            probability = float(probabilities[churn_index])

            if probability >= 0.70:
                risk = "High Risk"
                risk_color = "#ef4444"
                recommendation = (
                    "Prioritise this customer for retention. "
                    "Consider a personalised offer, contract incentive "
                    "or proactive customer support."
                )

            elif probability >= 0.40:
                risk = "Medium Risk"
                risk_color = "#f59e0b"
                recommendation = (
                    "Monitor this customer and improve engagement. "
                    "Consider checking service satisfaction and "
                    "offering relevant add-on benefits."
                )

            else:
                risk = "Low Risk"
                risk_color = "#22c55e"
                recommendation = (
                    "The customer currently has a relatively low "
                    "predicted churn risk. Continue regular engagement "
                    "and monitor changes in their behaviour."
                )

            st.markdown("---")

            st.markdown(
                '<div class="section-title">Prediction Results</div>',
                unsafe_allow_html=True
            )

            r1, r2, r3 = st.columns([1, 1, 1.4])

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

            # Probability gauge
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={
                        "suffix": "%",
                        "font": {"color": "#f8fafc", "size": 32}
                    },
                    title={
                        "text": "Customer Churn Probability",
                        "font": {"color": "#e2e8f0", "size": 18}
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickcolor": "#94a3b8"
                        },
                        "bar": {"color": risk_color},
                        "bgcolor": "#142138",
                        "borderwidth": 1,
                        "bordercolor": "#263b5b",
                        "steps": [
                            {
                                "range": [0, 40],
                                "color": "#183b37"
                            },
                            {
                                "range": [40, 70],
                                "color": "#51401e"
                            },
                            {
                                "range": [70, 100],
                                "color": "#512b34"
                            }
                        ]
                    }
                )
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                font_color="#e2e8f0",
                height=300
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.markdown(
                f"""
                <div class="info-card">
                    <h4>Risk Assessment: {risk}</h4>
                    <p>{recommendation}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "Note: This is a machine learning prediction, "
                "not a guarantee that a customer will or will not leave."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# =========================================================
# MODEL INSIGHTS PAGE
# =========================================================

elif page == "Model Insights":

    st.markdown(
        '<div class="main-title">Model Insights</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Understand the machine learning model and the features '
        'used for churn prediction.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 🤖 Model Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "XGBoost")
    col2.metric("Input Features", len(feature_columns))
    col3.metric("Output Classes", "2")

    st.markdown("---")

    st.markdown("### Feature Importance")

    if hasattr(model, "feature_importances_"):

        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(15)

        fig = px.bar(
            importance_df.sort_values(
                by="Importance",
                ascending=True
            ),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Features Influencing Predictions"
        )

        fig.update_traces(
            marker_color="#3b82f6"
        )

        fig.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            font_color="#e2e8f0",
            yaxis_title="",
            xaxis_title="Feature Importance"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Feature importance indicates how useful a feature was "
            "to the trained model. It does not establish causation."
        )

        st.markdown("#### Feature Importance Table")

        st.dataframe(
            importance_df.sort_values(
                by="Importance",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "Feature importance is not available for this model."
        )

    st.markdown("---")

    st.markdown("### How the Model Works")

    st.markdown("""
    1. Customer information is collected through the prediction form.
    2. Categorical variables are converted into numerical features.
    3. The input is aligned with the features used during model training.
    4. The trained XGBoost classifier generates a prediction.
    5. The application displays churn probability and a risk category.
    """)


# =========================================================
# ABOUT PROJECT PAGE
# =========================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About ChurnIQ</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'An end-to-end machine learning project for customer '
        'churn prediction and retention analysis.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h4>🎯 Project Objective</h4>
        <p>
        Customer churn occurs when customers stop using a company's
        products or services. This project uses machine learning
        to identify customers who may be at risk of leaving.
        </p>
    </div>

    <div class="info-card">
        <h4>🧠 Machine Learning Approach</h4>
        <p>
        The project uses an XGBoost classification model trained
        on customer demographic, service, tenure and billing data.
        </p>
    </div>

    <div class="info-card">
        <h4>📊 Technologies Used</h4>
        <p>
        Python • Pandas • NumPy • Scikit-learn • XGBoost •
        Plotly • Streamlit • Joblib
        </p>
    </div>

    <div class="info-card">
        <h4>💡 Business Value</h4>
        <p>
        Predictive churn analysis can help businesses identify
        customers who may need additional support and develop
        targeted customer retention strategies.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Project Dataset")

    st.write(
        "IBM Telco Customer Churn dataset"
    )

    st.write(
        f"Dataset size: {total_customers:,} customer records"
    )

    st.markdown("---")

    st.caption(
        "ChurnIQ | Customer Retention Intelligence | "
        "Machine Learning Project"
    )
