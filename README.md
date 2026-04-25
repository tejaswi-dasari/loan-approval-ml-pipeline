# Loan Approval Prediction System

## Project Overview

This project is an end-to-end machine learning pipeline that predicts whether a loan application will be approved or rejected based on applicant financial details.

The system takes inputs such as age, income, credit score, loan amount, employment years, and debt-to-income ratio. A Random Forest Classifier is trained on a synthetic loan applicant dataset and deployed through a Streamlit web application.

## Problem Statement

Loan approval decisions depend on multiple financial factors. This project demonstrates how machine learning can be used to automate and support loan approval prediction by analyzing applicant information.

## Features

- Synthetic loan applicant dataset generation
- Data preprocessing
- Machine learning model training
- Model evaluation using accuracy, precision, recall, and classification report
- Confusion matrix visualization
- Feature importance visualization
- Saved ML model using joblib
- FastAPI backend for prediction
- Streamlit web application for user interaction

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- FastAPI
- Uvicorn
- Streamlit

## Project Structure

```text
loan-approval-ml-pipeline
│
├── api
│   └── main.py
├── app
│   └── streamlit_app.py
├── data
│   └── loan_data.csv
├── models
│   └── loan_model.pkl
├── notebooks
├── reports
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── src
│   ├── generate_data.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
├── README.md
└── requirements.txt