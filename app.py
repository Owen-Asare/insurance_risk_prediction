import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import base64
import time
from huggingface_hub import hf_hub_download


# Page Title
st.set_page_config(
    page_title="Insurance Risk Prediction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Loading the image
def get_base64(image_path):
    with open(image_path, "rb") as image:
        return base64.b64encode(image.read()).decode()
    

    bg_image = get_base64("images/background.png")

# Loading model
@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id="Owen-Asare/insurance-risk-model",
        filename="insurance_risk_model.pk1"
    )

    columns_path = hf_hub_download(
        repo_id="Owen-Asare/insurance-risk-model",
        filename="model_columns.pk1"
    )

    model = joblib.load(model_path)
    model_columns = joblib.load(columns_path)

    return model, model_columns


with st.spinner("Loading machine learning model..."):
    model, model_columns = load_model()



# =====================================================
# LANDING PAGE SESSION STATE
# =====================================================

# Create a session variable to know whether
# the user is on the landing page or prediction page.
if "page" not in st.session_state:
    st.session_state.page = "landing"

bg_image = get_base64("images/background.png")

st.markdown(
    f"""
<style>

.stApp {{

background-image:
linear-gradient(
rgba(5,25,55,.80),
rgba(5,25,55,.80)
),
url("data:image/png;base64,{bg_image}");

background-size:cover;
background-position:center;
background-repeat:no-repeat;
background-attachment:fixed;

}}

</style>
""",
unsafe_allow_html=True
)

# =====================================================
# LANDING PAGE
# =====================================================

if st.session_state.page == "landing":

    st.markdown(
        """
        <div style="height:85vh;
                    display:flex;
                    flex-direction:column;
                    justify-content:center;
                    align-items:center;
                    text-align:center;">

            <h1 style="
                font-size:60px;
                color:white;
                font-weight:bold;
            ">
                🛡️ Insurance Risk Prediction System
            </h1>

            <h3 style="color:white;">
                AI-Powered Insurance Risk Assessment
            </h3>

            <br>

            <p style="
                color:white;
                font-size:22px;
                width:70%;
                margin:auto;
            ">

            Predict customer insurance risk using
            Machine Learning and Business Intelligence.

            </p>

        </div>

        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns([3,2,3])

    with col2:

        if st.button(
            "🚀 Start Application",
            use_container_width=True,
            type="primary"
        ):

            st.session_state.page = "prediction"

            st.rerun()

    st.stop()

# =====================================================
# PREDICTION PAGE
# =====================================================

if st.session_state.page == "prediction":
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

                    time.sleep(1.5)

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
                    st.success(risk)

                elif prediction <= 60:
                    risk = "🟡 Medium Risk"
                    st.warning(risk)

                else:
                    risk = "🔴 High Risk"
                    st.error(risk)


                st.subheader("📌 Summary")

                st.info(
                    f"""
    **Risk Score:** {prediction:.1f}

    **Risk Category:** {risk}


    """
                )