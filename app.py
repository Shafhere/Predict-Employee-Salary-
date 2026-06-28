import streamlit as st
import joblib
import pandas as pd

model = joblib.load("salary_model.pkl")

st.title("Employee Salary Prediction")

experience = st.number_input(
    "Years of Experience",
    min_value=0.0,
    max_value=50.0,
    value=2.0,
    step=0.5
)

if st.button("Predict Salary"):

    data = pd.DataFrame({
        "YearsExperience": [experience]
    })

    salary = model.predict(data)[0]

    st.success(f"Predicted Salary: ${salary:,.2f}")