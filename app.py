import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

#Configure the application
st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

#Load our saved model
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.joblib"

THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.joblib"

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    threshold = joblib.load(THRESHOLD_PATH)

    return model, threshold


model, threshold = load_model()

#Add the application heading
st.title("🏦 Bank Customer Churn Prediction")

st.write(
    """
    This application uses a trained machine learning model
    to estimate whether a bank customer is likely to churn.

    Enter the customer's information below to generate
    a prediction.
    """
)

st.divider()

#Create the customer input form
st.subheader("Customer Information")

with st.form("customer_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.number_input(
            "Credit Score",
            min_value=0,
            max_value=1000,
            value=650
        )

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=120,
            value=35
        )

        tenure = st.number_input(
            "Tenure (Years)",
            min_value=0,
            max_value=10,
            value=5
        )

    with col2:

        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

        num_products = st.selectbox(
            "Number of Products",
            [1, 2, 3, 4]
        )

        has_credit_card = st.selectbox(
            "Has Credit Card?",
            ["Yes", "No"]
        )

        is_active_member = st.selectbox(
            "Is Active Member?",
            ["Yes", "No"]
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=75000.0,
            step=1000.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

#Prepare customer information for prediction
if submitted:

    customer_data = pd.DataFrame({

        "CreditScore": [credit_score],

        "Geography": [geography],

        "Gender": [gender],

        "Age": [age],

        "Tenure": [tenure],

        "Balance": [balance],

        "NumOfProducts": [num_products],

        "HasCrCard": [
            1 if has_credit_card == "Yes" else 0
        ],

        "IsActiveMember": [
            1 if is_active_member == "Yes" else 0
        ],

        "EstimatedSalary": [estimated_salary]
    })

    #Generate the prediction
    churn_probability = model.predict_proba(
        customer_data
    )[0][1]

    prediction = int(
        churn_probability >= threshold
    )

    #Display the prediction
    st.divider()

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Estimated Churn Probability",
            f"{churn_probability:.2%}"
        )

    with col2:

        st.metric(
            "Decision Threshold",
            f"{threshold:.2%}"
        )

    if prediction == 1:

        st.error(
            "⚠️ This customer is predicted to churn."
        )

        st.write(
            "The model has classified this customer "
            "as a potential churn risk."
        )

    else:

        st.success(
            "✅ This customer is predicted to stay."
        )

        st.write(
            "The model has classified this customer "
            "as unlikely to churn."
        )

    st.progress(
        float(churn_probability)
    )

    st.caption(
        "This prediction is an estimate from the trained "
        "model, not a guarantee of future customer behaviour."
    )

    with st.expander("View customer information used"):

        st.dataframe(
            customer_data,
            use_container_width=True
        )
