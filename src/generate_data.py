import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

data = pd.DataFrame({
    "age": np.random.randint(21, 65, n),
    "income": np.random.randint(25000, 150000, n),
    "credit_score": np.random.randint(300, 850, n),
    "loan_amount": np.random.randint(5000, 50000, n),
    "employment_years": np.random.randint(0, 30, n),
    "debt_to_income": np.round(np.random.uniform(0.1, 0.8, n), 2)
})

data["approved"] = (
    (data["credit_score"] > 650) &
    (data["income"] > 50000) &
    (data["debt_to_income"] < 0.45)
).astype(int)

data.to_csv("data/loan_data.csv", index=False)

print("Dataset created successfully!")
print(data.head())
print("Shape:", data.shape)