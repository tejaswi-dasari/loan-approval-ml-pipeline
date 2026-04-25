from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Loan Approval Prediction API")

model = joblib.load("models/loan_model.pkl")


class LoanInput(BaseModel):
    age: int
    income: int
    credit_score: int
    loan_amount: int
    employment_years: int
    debt_to_income: float


@app.get("/")
def home():
    return {"message": "Loan Approval Prediction API is running"}


@app.post("/predict")
def predict_loan(data: LoanInput):
    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result = "Approved"
    else:
        result = "Rejected"

    return {
        "loan_status": result
    }