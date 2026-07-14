import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# Loading model
model = joblib.load("insurance_risk_model.pk1")
model_columns = joblib.load("model_columns.pk1")

# Page Title
st.set_page_config(
    page_title="Insurance Risk Prediction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

.main{
    background-color:#F5F7FA;
}

.block-container{
    padding-top:2rem;
}

h1,h2,h3{
    color:#0A2647;
}

.stButton>button{
    width:100%;
    height:55px;
    background:#0A2647;
    color:white;
    border-radius:12px;
    border:none;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#144272;
}

div[data-testid="metric-container"]{
    background:white;
    border-radius:12px;
    padding:15px;
    box-shadow:0px 2px 10px rgba(0,0,0,.08);
}

</style>
""", unsafe_allow_html=True)

st.title("🛡️ Insurance Risk Assessment System")

st.caption(
    "Predict customer insurance risk using Machine Learning and Business Intelligence."
)

left, right = st.columns([1.2, 1])

with left:

    st.subheader("📋 Customer Information")

    age = st.number_input(
        "👤 Age",
        min_value=18,
        max_value=100,
        value=None,
        placeholder="Enter customer's age"
    )

    income = st.number_input(
        "💰 Monthly Income (GHS)",
        min_value=0.0,
        value=None,
        placeholder="Enter monthly income"
    )

    bmi = st.number_input(
    "⚖️ Body Mass Index (BMI)",
    min_value=10.0,
    max_value=50.0,
    value=None,
    placeholder="Enter BMI (10 - 50)",
    help="Valid BMI range: 10 to 50."
    )

    dependents = st.selectbox(
        "👨‍👩‍👧 Number of Dependents",
        options=list(range(0, 11)),
        index=None,
        placeholder="Select number of dependents"
    )

    st.markdown("---")

    st.subheader("🩺 Health & Claims Information")

    claim_frequency = st.selectbox(
        "📄 Claim Frequency",
        options=[0, 1, 2, 3, 4],
        index=None,
        placeholder="Select claim frequency"
    )

    smoker = st.selectbox(
        "🚬 Smoking Status",
        options=["No", "Yes"],
        index=None,
        placeholder="Select smoking status"
    )

    claim_severity = st.selectbox(
        "📊 Claim Severity",
        options=["Low", "Medium", "High"],
        index=None,
        placeholder="Select claim severity"
    )

    payment = st.selectbox(
        "💳 Payment Behaviour",
        options=[
            "Consistent",
            "Occasionally Late",
            "Frequently Late"
        ],
        index=None,
        placeholder="Select payment behaviour"
    )

with right:

    st.subheader("📊 Prediction Result")

    if st.button("🔍 Predict Risk", use_container_width=True):

        # Check if all fields have been completed
        if any(v is None for v in [
            age,
            income,
            bmi,
            dependents,
            claim_frequency,
            smoker,
            claim_severity,
            payment
        ]):
            st.warning("⚠️ Please complete all fields before making a prediction.")

        else:

            with st.spinner("🔍 Analyzing customer profile..."):

                # Create input dataframe
                input_data = pd.DataFrame(
                    0,
                    index=[0],
                    columns=model_columns
                )

                # Numerical features
                input_data["Age"] = age
                input_data["Monthly_Income_GHS"] = income
                input_data["BMI"] = bmi
                input_data["Dependents"] = dependents
                input_data["Claim_Frequency"] = claim_frequency

                # Smoker
                if smoker == "Yes":
                    input_data["Smoker_Yes"] = 1

                # Payment Behaviour
                if payment == "Frequently Late":
                    input_data["Payment_Behavior_Frequently Late"] = 1

                elif payment == "Occasionally Late":
                    input_data["Payment_Behavior_Occasionally Late"] = 1

                # Claim Severity
                if claim_severity == "High":
                    input_data["Claim_Severity_High"] = 1

                elif claim_severity == "Medium":
                    input_data["Claim_Severity_Medium"] = 1

                elif claim_severity == "Low":
                    input_data["Claim_Severity_Low"] = 1

                # Predict
                prediction = float(model.predict(input_data)[0])

            # Display metrics
            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "🎯 Risk Score",
                    f"{prediction:.1f}"
                )

            # Risk category and premium
            if prediction <= 30:
                risk = "🟢 Low Risk"
                premium = "GHS 1,500"
                st.success(risk)

            elif prediction <= 60:
                risk = "🟡 Medium Risk"
                premium = "GHS 2,500"
                st.warning(risk)

            else:
                risk = "🔴 High Risk"
                premium = "GHS 4,000"
                st.error(risk)

            with col2:
                st.metric(
                    "💰 Recommended Premium",
                    premium
                )

            st.markdown("---")

            st.subheader("📌 Summary")

            st.info(
                f"""
**Risk Score:** {prediction:.1f}

**Risk Category:** {risk}

**Recommendation:** The customer is classified as **{risk.replace('🟢','').replace('🟡','').replace('🔴','').strip()}** based on the provided profile. The recommended premium is **{premium}**.
"""
            )