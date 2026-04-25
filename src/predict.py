import joblib
import pandas as pd

model = joblib.load("models/loan_model.pkl")

sample = pd.DataFrame([{
    "age": 28,
    "income": 75000,
    "credit_score": 720,
    "loan_amount": 20000,
    "employment_years": 4,
    "debt_to_income": 0.30
}])

prediction = model.predict(sample)[0]

if prediction == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")