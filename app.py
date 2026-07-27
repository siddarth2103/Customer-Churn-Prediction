import os
import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("model/churn_model.pkl")
features = joblib.load("model/features.pkl")

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
.main {
    padding: 2rem;
}
.stButton>button {
    width:100%;
    background-color:#1f77b4;
    color:white;
    font-size:18px;
    border-radius:8px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("📊 Customer Churn Prediction")

st.sidebar.markdown("""
### About

Predict whether a telecom customer is likely to churn using Machine Learning.

### Models Evaluated
- Logistic Regression
- Decision Tree
- Random Forest

### Dataset
IBM Telco Customer Churn Dataset

---
Created using **Python**, **Scikit-Learn**, and **Streamlit**
""")

st.sidebar.markdown("---")
st.sidebar.subheader("Model Performance")
st.sidebar.metric("Best Model", "Logistic Regression")
st.sidebar.metric("Accuracy", "80.41%")
st.sidebar.metric("ROC-AUC", "84.24%")

# -----------------------------
# Title
# -----------------------------
st.title("📊 Telecom Customer Churn Prediction")
st.caption(
    "Machine Learning powered churn prediction dashboard"
)
st.write("Fill in the customer details below.")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox(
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

with col2:

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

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
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=1000.0
    )

# -----------------------------
# Create DataFrame
# -----------------------------
sample = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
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
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

sample = pd.get_dummies(sample)
sample = sample.reindex(columns=features, fill_value=0)

# -----------------------------
# Prediction
# -----------------------------
left, center, right = st.columns([1, 2, 1])

with center:
    predict = st.button("Predict Churn", use_container_width=True)

# Bug 1 fix: prediction, probability, and prediction_df/download button
# all previously lived outside this block, so the app crashed with a
# NameError on first load (before the button was ever clicked). Everything
# that depends on `prediction`/`probability` now lives inside `if predict:`.
if predict:

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]
    confidence = max(model.predict_proba(sample)[0])

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🔴 This customer is likely to churn.")
    else:
        st.success("🟢 This customer is likely to stay.")

    st.metric(
        label="Churn Probability",
        value=f"{probability * 100:.2f}%"
    )
    st.metric(
        label="Prediction Confidence",
        value=f"{confidence * 100:.2f}%"
    )

    st.progress(float(probability))

    if probability > 0.75:
        st.error("🔴 High Risk Customer")
    elif probability > 0.50:
        st.warning("🟡 Medium Risk Customer")
    else:
        st.success("🟢 Low Risk Customer")

    st.subheader("Customer Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Gender",
            "Tenure",
            "Monthly Charges",
            "Total Charges",
            "Contract",
            "Internet Service",
            "Payment Method"
        ],
        "Value": [
            gender,
            tenure,
            monthly,
            total,
            contract,
            internet,
            payment
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    prediction_df = pd.DataFrame({
        "Prediction": [
            "Churn" if prediction else "Stay"
        ],
        "Probability": [
            round(probability * 100, 2)
        ]
    })

    st.download_button(
        "📥 Download Prediction",
        prediction_df.to_csv(index=False),
        file_name="prediction.csv",
        mime="text/csv"
    )

# -----------------------------
# Feature Importance
# Bug 2 fix: st.image() raised an error whenever this file was missing
# (e.g. on a fresh clone before the plot was generated). Now it's only
# shown if the file actually exists.
# -----------------------------
if os.path.exists("model/feature_importance.png"):
    st.divider()
    st.subheader("Top Features Influencing Churn")
    st.image(
        "model/feature_importance.png",
        use_container_width=True
    )

st.markdown("---")

st.markdown(
"""
Developed using

- Python
- Scikit-Learn
- Pandas
- Streamlit

Dataset:
IBM Telco Customer Churn
"""
)

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and Scikit-Learn")