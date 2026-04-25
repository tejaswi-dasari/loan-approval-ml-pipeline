import streamlit as st
import joblib
import pandas as pd
import os

model = joblib.load("models/loan_model.pkl")

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="💰",
    layout="centered"
)

st.title("💰 Loan Approval Prediction System")
st.write(
    "This application predicts whether a loan application is likely to be approved or rejected based on applicant financial details."
)

st.divider()

st.subheader("Applicant Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=80, value=28)
    income = st.number_input("Annual Income ($)", min_value=10000, max_value=300000, value=75000)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=720)

with col2:
    loan_amount = st.number_input("Loan Amount ($)", min_value=1000, max_value=100000, value=20000)
    employment_years = st.number_input("Employment Years", min_value=0, max_value=40, value=4)
    debt_to_income = st.number_input(
        "Debt-to-Income Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.30,
        step=0.01
    )

st.divider()

if st.button("Predict Loan Status", use_container_width=True):
    input_data = pd.DataFrame([{
        "age": age,
        "income": income,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "employment_years": employment_years,
        "debt_to_income": debt_to_income
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success("✅ Loan Approved")
        st.write(f"Approval confidence: **{round(probability[1] * 100, 2)}%**")
    else:
        st.error("❌ Loan Rejected")
        st.write(f"Rejection confidence: **{round(probability[0] * 100, 2)}%**")

st.divider()

st.subheader("Model Information")

st.write(
    """
    **Model Used:** Random Forest Classifier  
    **Problem Type:** Binary Classification  
    **Target Output:** Approved or Rejected  
    **Dataset Type:** Synthetic loan applicant dataset  
    """
)

if os.path.exists("reports/confusion_matrix.png"):
    st.subheader("Confusion Matrix")
    st.image("reports/confusion_matrix.png")

if os.path.exists("reports/feature_importance.png"):
    st.subheader("Feature Importance")
    st.image("reports/feature_importance.png")