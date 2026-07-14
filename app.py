import streamlit as st
import pandas as pd
import joblib


# Loading model
model = joblib.load("insurance_risk_model.pk1")
model_columns = joblib.load("model_columns.pk1")

# Page Title
st.set_page_config(page_title= "Insurance Risk Prediction")
st.title("Insurance Customer Risk Prediction")
st.write("Predict the insurance risk of a customer")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100
)

income = st.number_input(
    "Monthly Income (GHS)"
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=50.0
)

dependents = st.slider(
    "Dependents",
    0,
    10,
    2
)

claim_frequency = st.slider(
    "Claim Frequency",
    0,
    4,
    0
)

smoker = st.selectbox(
    "Smoker",
    ["No", "Yes"]
)

payment = st.selectbox(
    "Payment Behaviour",
    [
        "Consistent",
        "Occasionally Late",
        "Frequently Late"
    ]
)

claim_severity = st.selectbox(
    "Claim Severity",
    [
        "Low",
        "Medium",
        "High"
    ]
)

if st.button("Predict Risk Score"):

    input_data = pd.DataFrame(0, index=[0], columns=model_columns)

    input_data["Age"] = age
    input_data["Monthly_Income_GHS"] = income
    input_data["BMI"] = bmi
    input_data["Dependents"] = dependents
    input_data["Claim_Frequency"] = claim_frequency

    if smoker == "Yes":
        input_data["Smoker_Yes"] = 1

    if payment == "Frequently Late":
        input_data["Payment_Behavior_Frequently Late"] = 1

    elif payment == "Occasionally Late":
        input_data["Payment_Behavior_Occasionally Late"] = 1

    if claim_severity == "High":
        input_data["Claim_Severity_High"] = 1

    elif claim_severity == "Low":
        input_data["Claim_Severity_Low"] = 1

    elif claim_severity == "Medium":
        input_data["Claim_Severity_Medium"] = 1

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Risk Score: {prediction:.2f}")


    if prediction <= 30:
        st.success("🟢 Low Risk")

    elif prediction <= 60:
        st.warning("🟡 Medium Risk")

    else:
        st.error("🔴 High Risk")