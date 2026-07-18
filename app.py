import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import base64
import time

from io import BytesIO
from huggingface_hub import hf_hub_download


# Page Title
st.set_page_config(
    page_title="Enterprise Life Insurance",
    page_icon="🐎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# INITIALIZE SESSION STATE
# ==========================================

if "page" not in st.session_state:
    st.session_state.page = "landing"

# Loading the image
def get_base64(image_path):
    with open(image_path, "rb") as image:
        return base64.b64encode(image.read()).decode()
    

    bg_image = get_base64("images/background.png")

# Loading model from hugging face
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

# 
with st.spinner("Loading App"):
    model, model_columns = load_model()



# ===========================
# LANDING PAGE
# ===========================

if st.session_state.page == "landing":
    st.markdown("""
                <h1 style="
                    color:#00943b;
                    font-size:58px;
                    font-weight:800;
                    margin-bottom:20px;">
                🐎Enterprise Life Insurance
                </h1>

                <p style="
                    color:#ffffff;
                    font-size:24px;
                    font-weight:600;">
                Welcome to Enterprise Life Insurance Risk Prediction System.
                </p>

                <p style="
                    color:#ffffff;
                    font-size:20px;
                    line-height:1.8;">
                This application uses Machine Learning to estimate the insurance risk of a customer
                based on personal, financial and claims information.
                </p>

                <p style="
                    color:#00C853;
                    font-size:20px;
                    font-weight:bold;">
                Click the button below to begin.
                </p>""",     unsafe_allow_html=True
                )

    # Display the background image
    st.image("images/background2.jpeg", use_container_width=True)

    # Add some spacing
    st.markdown("<br>", unsafe_allow_html=True)

   

    st.markdown("<br>", unsafe_allow_html=True)

    # Center the button
    left, middle, right = st.columns([2,2,2])

    with middle:
        st.markdown("""
                        <style>
                        div.stButton > button {
                            background-color: #00843D;
                            color: white;
                            border-radius: 10px;
                            border: none;
                            height: 3em;
                            font-size: 18px;
                            font-weight: bold;
                        }

                        div.stButton > button:hover {
                            background-color: #006B31;
                            color: white;
                        }
                        </style>""",   unsafe_allow_html=True)

        # APPLICATION BUTTON
        if st.button(
            "🚀 Start Application",
            use_container_width=True,
           # type="primary"
        ):
            st.session_state.page = "prediction"
            st.rerun()
        st.stop()

# =====================================================
# PREDICTION PAGE
# =====================================================

if st.session_state.page == "prediction":
    # ========================================
    # SIDEBAR PAGE
    # ========================================

    # Back to Landing Page
    if st.sidebar.button("🏠Home", use_container_width=True):
        st.session_state.page = "landing"
        st.rerun()
    st.sidebar.title("Assessment Mode")
    st.sidebar.markdown("""
                        <hr style="border:1px solid #00A651;">
                        """,   unsafe_allow_html=True
                        )
    

    mode = st.sidebar.radio(
    "Choose Assessment Mode",
    (
        "👤 Single Customer",
        "📁 Bulk Customer Dataset"
    )
)
    st.markdown("""
                <style>

                /* Sidebar background */
                [data-testid="stSidebar"] {
                    background-color: #0E1A24;
                }

                /* Sidebar title */
                [data-testid="stSidebar"] h1 {
                    color: #00A651;
                    font-weight: bold;
                }

                /* Radio label */
                [data-testid="stSidebar"] label,
                [data-testid="stSidebar"] p {
                    color: white;
                    font-size: 16px;
                }

                /* Radio button selected text */
                [data-testid="stSidebar"] .stRadio label {
                    color: white;
                }

                /* Horizontal line */
                [data-testid="stSidebar"] hr {
                    border-color: #00A651;
                }

                </style>""",  unsafe_allow_html=True)
    

    # ====================================
    # SINGLE CUSTOMER
    # ====================================

    if mode == "👤 Single Customer":

        st.markdown("""
                    <h1 style="
                        text-align: center;
                        color: #00A651;
                        font-size: 48px;
                        font-weight: 700;
                        margin-bottom: 10px;
                    ">
                    Insurance Risk Assessment System
                    </h1>

                    <h2 style="
                        text-align: center;
                        color: #ffffff;
                        font-size: 20px;
                        margin-top: 0;
                        margin-bottom: 35px;
                    ">
                    Predict customer insurance risk using <strong>Machine Learning</strong> and
                    <strong>Business Intelligence</strong>.
                    </h2>""",    unsafe_allow_html=True
                    )

        left_space, content, right_space = st.columns([2, 3, 2])

        with content:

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

            st.markdown("---")

            st.markdown("""
                        <style>
                        div.stButton > button {
                            background-color: #00843D;
                            color: white;
                            border-radius: 10px;
                            border: none;
                            height: 3em;
                            font-size: 18px;
                            font-weight: bold;
                        }

                        div.stButton > button:hover {
                            background-color: #006B31;
                            color: white;
                        }
                        </style>""",   unsafe_allow_html=True)

            if st.button("🛡️ Run Assessment", use_container_width=True):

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
    

# ===================================
# BULK CUSTOMERS
# ===================================
if mode == "📁 Bulk Customer Dataset":

    st.title("📁 Bulk Customer Risk Assessment")

    uploaded_file = st.file_uploader(
        "Upload Customer Dataset",
        type=["csv", "xlsx"]
    )

    
    if uploaded_file is not None:

        # Read the file
        if uploaded_file.name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.write(f"Dataset contains **{len(df):,}** customer records.")
        st.dataframe(df.head(20), use_container_width=True)

        # Validate columns
        required_columns = [
            "Age",
            "Monthly_Income_GHS",
            "BMI",
            "Dependents",
            "Claim_Frequency",
            "Smoker",
            "Payment_Behavior",
            "Claim_Severity"
        ]

        missing = [col for col in required_columns if col not in df.columns]

        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            st.stop()

        st.success("✅ All required columns are present.")

        # Prepare data
        prediction_df = df.copy()

        prediction_df = pd.get_dummies(
            prediction_df,
            columns=[
                "Smoker",
                "Payment_Behavior",
                "Claim_Severity"
            ],
            drop_first=True
        )

        # Match training columns
        for col in model_columns:
            if col not in prediction_df.columns:
                prediction_df[col] = 0

        prediction_df = prediction_df[model_columns]

        # Run Prediction
        if st.button("🛡️ Run Assessment", key="bulk_predict"):

            with st.spinner("Assessing customer risk..."):

                predictions = model.predict(prediction_df)

                df["Risk Score"] = predictions

                # Risk Category
                def risk_category(score):
                    if score < 30:
                        return "Low"
                    elif score < 60:
                        return "Medium"
                    else:
                        return "High"

                df["Risk Category"] = df["Risk Score"].apply(risk_category)

                report_df = df[[
                    "Full_Name",
                    "Risk Score",
                    "Risk Category"
                ]]

                st.success(f"✅ Risk assessment completed for **{len(report_df):,}** customers.")

                st.subheader("Risk Assessment Report (Preview)")
                st.dataframe(
                    report_df.head(20),
                    use_container_width=True
                )

                # Create downloadable Excel
                output = BytesIO()

                with pd.ExcelWriter(output, engine="openpyxl") as writer:
                    report_df.to_excel(
                        writer,
                        index=False,
                        sheet_name="Risk Assessment"
                    )

                st.download_button(
                    label="📥 Download Full Risk Assessment Report",
                    data=output.getvalue(),
                    file_name="Enterprise_Life_Risk_Assessment.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )

                st.success("✅ Risk Assessment Completed!")