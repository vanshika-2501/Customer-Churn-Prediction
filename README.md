# 📊 ChurnIQ – Customer Churn Prediction & Retention System

An end-to-end Machine Learning project that predicts customer churn using **XGBoost** and provides an interactive dashboard to analyze customer behaviour, identify high-risk customers, and support customer retention strategies.

\<p align="center">
&#x20; \<a href="[https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/](https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/)">
&#x20;   \<strong>🚀 LIVE DEMO – TRY CHURNIQ\</strong>
&#x20; \</a>
\</p>

---

## 🌐 Live Application

**Try the deployed application:**
[https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/](https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/)

## 📌 Project Overview

Customer churn occurs when customers stop using a company's products or services. Retaining existing customers is essential for businesses to maintain revenue and long-term growth.

ChurnIQ uses machine learning to predict whether a customer is likely to leave a service. It also provides an interactive dashboard where users can explore churn patterns, analyze customer behaviour, and assess individual customer risk.

## ✨ Key Features

- **Customer Churn Prediction:** Predict whether a customer is likely to churn.
- **Churn Probability:** Display the probability of a customer leaving.
- **Risk Classification:** Categorize customers into Low, Medium, and High Risk.
- **Interactive Dashboard:** View customer statistics and key performance indicators.
- **Customer Analytics:** Explore churn patterns based on tenure, contract type, payment method, and monthly charges.
- **Feature Importance:** Understand which features contribute most to model predictions.
- **Retention Recommendations:** Display suggested actions based on predicted customer risk.

## 🧠 Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. Data collection and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Categorical feature encoding
5. Train-test splitting
6. Handling class imbalance and model experimentation
7. Model training and evaluation
8. Model comparison using classification metrics
9. Model saving using Joblib
10. Integration with a Streamlit web application

### Models Explored

- Logistic Regression
- Balanced Logistic Regression
- Random Forest
- Balanced Random Forest
- XGBoost Classifier

**Final integrated model: XGBoost Classifier**

## 📊 Dataset

**Dataset:** IBM Telco Customer Churn Dataset

The dataset contains **7,043 customer records** with information such as:

- Customer demographics
- Tenure
- Internet and phone services
- Contract details
- Payment methods
- Monthly charges
- Total charges
- Churn status

## 🛠️ Tech Stack

| Technology           | Purpose                            |
| -------------------- | ---------------------------------- |
| Python               | Programming language               |
| Pandas               | Data manipulation                  |
| NumPy                | Numerical operations               |
| Matplotlib & Seaborn | Data visualization                 |
| Scikit-learn         | Preprocessing and model evaluation |
| XGBoost              | Machine learning model             |
| Plotly               | Interactive charts                 |
| Streamlit            | Web application                    |
| Joblib               | Model serialization                |
| Git & GitHub         | Version control                    |

## 📁 Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── feature_columns.pkl
│
├── notebooks/
│   └── Customer_Churn_Analysis.ipynb
│
├── src/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

Follow these steps to run ChurnIQ locally.

### 1. Clone the repository

```bash
git clone https://github.com/vanshika-2501/Customer-Churn-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Customer-Churn-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app/app.py
```

### 5. Open the application

# 📊 ChurnIQ – Customer Churn Prediction & Retention System

An end-to-end Machine Learning project that predicts customer churn using **XGBoost** and provides an interactive dashboard to analyze customer behaviour, identify high-risk customers, and support customer retention strategies.

\<p align="center"> \<a href="[https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/](https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/)"> \<strong>🚀 LIVE DEMO – TRY CHURNIQ\</strong> \</a> \</p>

---

## 🌐 Live Application

**Try the deployed application:**
[https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/](https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/)

## 📌 Project Overview

Customer churn occurs when customers stop using a company's products or services. Retaining existing customers is essential for businesses to maintain revenue and long-term growth.

ChurnIQ uses machine learning to predict whether a customer is likely to leave a service. It also provides an interactive dashboard where users can explore churn patterns, analyze customer behaviour, and assess individual customer risk.

## ✨ Key Features

- **Customer Churn Prediction:** Predict whether a customer is likely to churn.
- **Churn Probability:** Display the probability of a customer leaving.
- **Risk Classification:** Categorize customers into Low, Medium, and High Risk.
- **Interactive Dashboard:** View customer statistics and key performance indicators.
- **Customer Analytics:** Explore churn patterns based on tenure, contract type, payment method, and monthly charges.
- **Feature Importance:** Understand which features contribute most to model predictions.
- **Retention Recommendations:** Display suggested actions based on predicted customer risk.

## 🧠 Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. Data collection and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Categorical feature encoding
5. Train-test splitting
6. Handling class imbalance and model experimentation
7. Model training and evaluation
8. Model comparison using classification metrics
9. Model saving using Joblib
10. Integration with a Streamlit web application

### Models Explored

- Logistic Regression
- Balanced Logistic Regression
- Random Forest
- Balanced Random Forest
- XGBoost Classifier

**Final integrated model: XGBoost Classifier**

## 📊 Dataset

**Dataset:** IBM Telco Customer Churn Dataset

The dataset contains **7,043 customer records** with information such as:

- Customer demographics
- Tenure
- Internet and phone services
- Contract details
- Payment methods
- Monthly charges
- Total charges
- Churn status

## 🛠️ Tech Stack

| Technology           | Purpose                            |
| -------------------- | ---------------------------------- |
| Python               | Programming language               |
| Pandas               | Data manipulation                  |
| NumPy                | Numerical operations               |
| Matplotlib & Seaborn | Data visualization                 |
| Scikit-learn         | Preprocessing and model evaluation |
| XGBoost              | Machine learning model             |
| Plotly               | Interactive charts                 |
| Streamlit            | Web application                    |
| Joblib               | Model serialization                |
| Git & GitHub         | Version control                    |

## 📁 Project Structure

```
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── feature_columns.pkl
│
├── notebooks/
│   └── Customer_Churn_Analysis.ipynb
│
├── src/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

Follow these steps to run ChurnIQ locally.

### 1. Clone the repository

```
git clone https://github.com/vanshika-2501/Customer-Churn-Prediction.git
```

### 2. Navigate to the project directory

```
cd Customer-Churn-Prediction
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```
python -m streamlit run app/app.py
```

### 5. Open the application

Visit:

```
https://customer-churn-prediction-zmhqbcabkqkcxplop38zqh.streamlit.app/
```

## 📈 Model Evaluation

Multiple classification algorithms were explored and compared using:

- Accuracy
- Precision
- Recall
- F1 Score

The project considers the trade-off between identifying customers likely to churn and avoiding unnecessary retention interventions.

## 🔮 Future Improvements

- Integrate SHAP for explainable AI and individual prediction explanations.
- Improve model performance through hyperparameter tuning.
- Add customer-level retention campaign tracking.
- Integrate a database for storing prediction history.
- Add downloadable customer risk reports.
- Explore real-time prediction APIs.

## 👩‍💻 Author

**Vanshika Srivastava**
Third-Year Artificial Intelligence & Machine Learning Student

- GitHub: [@vanshika-2501](https://github.com/vanshika-2501)

---

⭐ If you find this project interesting, feel free to explore the repository!

**Built with Python, Machine Learning, XGBoost, and Streamlit.**

## 📈 Model Evaluation

Multiple classification algorithms were explored and compared using:

- Accuracy
- Precision
- Recall
- F1 Score

The project considers the trade-off between identifying customers likely to churn and avoiding unnecessary retention interventions.

## 🔮 Future Improvements

- Integrate SHAP for explainable AI and individual prediction explanations.
- Improve model performance through hyperparameter tuning.
- Add customer-level retention campaign tracking.
- Integrate a database for storing prediction history.
- Add downloadable customer risk reports.
- Explore real-time prediction APIs.

## 👩‍💻 Author

**Vanshika Srivastava**
Third-Year Artificial Intelligence & Machine Learning Student

- GitHub: [@vanshika-2501](https://github.com/vanshika-2501)

---

⭐ If you find this project interesting, feel free to explore the repository!

**Built with Python, Machine Learning, XGBoost, and Streamlit.**

