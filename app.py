import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# -------------------------------------------------------------------
# Page configuration and styling
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Bank Customer Churn | ML Risk Assessment",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px;}
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 16px;
        border-radius: 12px;
    }
    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 16px;
        border: 1px solid rgba(128,128,128,.22);
        background: linear-gradient(115deg, rgba(30,80,130,.12), rgba(30,150,130,.08));
        margin-bottom: 1rem;
    }
    .muted {opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.joblib"
THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.joblib"


# -------------------------------------------------------------------
# Load the complete fitted pipeline and tuned decision threshold
# -------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(f"Threshold file not found: {THRESHOLD_PATH}")

    fitted_pipeline = joblib.load(MODEL_PATH)
    decision_threshold = float(joblib.load(THRESHOLD_PATH))
    return fitted_pipeline, decision_threshold


try:
    model, threshold = load_artifacts()
except Exception as exc:
    st.error("The model artifacts could not be loaded.")
    st.exception(exc)
    st.stop()


# -------------------------------------------------------------------
# Header
# -------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0;">🏦 Bank Customer Churn Prediction</h1>
      <p style="margin:.55rem 0 0 0;">
        An interactive machine learning application for estimating customer
        churn risk from account and customer characteristics.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Machine learning portfolio project · Random Forest classification · "
    "Optimized decision threshold"
)

with st.sidebar:
    st.header("About this application")
    st.write(
        "Enter a customer's information to estimate the likelihood that "
        "the customer will leave the bank."
    )
    st.divider()
    st.subheader("How to interpret the result")
    st.write(
        "**Churn probability** is the model-estimated probability for the "
        "churn class. The final label is determined using the tuned decision "
        "threshold saved with the model."
    )
    st.caption(
        "This is a demonstration tool, not a production banking decision "
        "system. Predictions are estimates and should not be treated as "
        "guarantees."
    )

st.subheader("Customer profile")
st.write("Enter the customer's details in the sections below.")

# -------------------------------------------------------------------
# Input form
# -------------------------------------------------------------------
with st.form("customer_prediction_form"):
    profile_col, account_col = st.columns(2, gap="large")

    with profile_col:
        st.markdown("#### 👤 Personal information")
        credit_score = st.number_input(
            "Credit score", min_value=0, max_value=1000, value=650, step=1,
            help="Enter the customer's credit score.",
        )
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input(
            "Age", min_value=18, max_value=120, value=35, step=1
        )

    with account_col:
        st.markdown("#### 💳 Account information")
        tenure = st.number_input(
            "Tenure (years)", min_value=0, max_value=10, value=5, step=1
        )
        balance = st.number_input(
            "Account balance", min_value=0.0, value=50000.0,
            step=1000.0, format="%.2f",
        )
        num_products = st.selectbox("Number of bank products", [1, 2, 3, 4])
        has_credit_card = st.radio(
            "Has a credit card?", ["Yes", "No"], horizontal=True
        )
        is_active_member = st.radio(
            "Is an active member?", ["Yes", "No"], horizontal=True
        )
        estimated_salary = st.number_input(
            "Estimated salary", min_value=0.0, value=75000.0,
            step=1000.0, format="%.2f",
        )

    submitted = st.form_submit_button(
        "Assess churn risk", type="primary", use_container_width=True
    )


# -------------------------------------------------------------------
# Prediction and results
# -------------------------------------------------------------------
if submitted:
    customer_data = pd.DataFrame(
        {
            "CreditScore": [credit_score],
            "Geography": [geography],
            "Gender": [gender],
            "Age": [age],
            "Tenure": [tenure],
            "Balance": [balance],
            "NumOfProducts": [num_products],
            "HasCrCard": [1 if has_credit_card == "Yes" else 0],
            "IsActiveMember": [1 if is_active_member == "Yes" else 0],
            "EstimatedSalary": [estimated_salary],
        }
    )

    try:
        # Identify the positive class by its label rather than assuming
        # that probability column 1 always represents churn.
        class_labels = list(model.classes_)
        if 1 not in class_labels:
            raise ValueError(
                f"Expected churn class label 1, but found {class_labels}."
            )
        churn_class_index = class_labels.index(1)
        churn_probability = float(
            model.predict_proba(customer_data)[0][churn_class_index]
        )
        prediction = int(churn_probability >= threshold)

    except Exception as exc:
        st.error("Prediction could not be generated. Check the input schema "
                 "and saved model pipeline.")
        st.exception(exc)
        st.stop()

    st.divider()
    st.subheader("Assessment result")

    result_col, probability_col, threshold_col = st.columns([1.25, 1, 1])

    with result_col:
        if prediction == 1:
            st.error("### ⚠️ Potential churn risk")
            st.write(
                "The model classifies this customer as belonging to the "
                "potential churn group at the selected decision threshold."
            )
        else:
            st.success("### ✅ Lower predicted churn risk")
            st.write(
                "The model classifies this customer as belonging to the "
                "predicted stay group at the selected decision threshold."
            )

    with probability_col:
        st.metric("Estimated churn probability", f"{churn_probability:.1%}")

    with threshold_col:
        st.metric("Decision threshold", f"{threshold:.1%}")

    st.write("**Churn probability scale**")
    st.progress(float(np.clip(churn_probability, 0.0, 1.0)))
    st.caption(
        "The probability is the model's estimate. The classification label "
        "depends on whether it meets or exceeds the tuned threshold."
    )

    with st.expander("View submitted customer information"):
        st.dataframe(customer_data, use_container_width=True, hide_index=True)

    # ----------------------------------------------------------------
    # SHAP explanation for the individual prediction
    # ----------------------------------------------------------------
    with st.expander("Understand this prediction (SHAP explanation)"):
        st.write(
            "SHAP estimates how each input feature contributes to the "
            "model output. Positive SHAP values push the prediction toward "
            "the churn class; negative values push it away from churn."
        )
        try:
            import shap
            import matplotlib.pyplot as plt

            # The saved object is expected to be a fitted sklearn Pipeline:
            # preprocessing steps followed by the fitted tree estimator.
            if not hasattr(model, "steps") or len(model.steps) < 2:
                raise TypeError(
                    "The saved model is not a multi-step sklearn Pipeline. "
                    "SHAP integration needs to be adapted to its structure."
                )

            preprocessing_pipeline = model[:-1]
            tree_estimator = model.steps[-1][1]
            transformed_customer = preprocessing_pipeline.transform(customer_data)

            try:
                feature_names = list(
                    preprocessing_pipeline.get_feature_names_out()
                )
            except Exception:
                feature_names = [
                    f"Feature {i + 1}"
                    for i in range(transformed_customer.shape[1])
                ]

            explainer = shap.TreeExplainer(tree_estimator)
            shap_values = explainer.shap_values(transformed_customer)

            # SHAP versions differ in the shape/type returned for classifiers.
            if isinstance(shap_values, list):
                values_for_churn = np.asarray(shap_values[churn_class_index])[0]
            else:
                shap_array = np.asarray(shap_values)
                if shap_array.ndim == 3:
                    values_for_churn = shap_array[0, :, churn_class_index]
                elif shap_array.ndim == 2:
                    values_for_churn = shap_array[0]
                else:
                    raise ValueError(
                        f"Unsupported SHAP output shape: {shap_array.shape}"
                    )

            expected_value = explainer.expected_value
            if isinstance(expected_value, (list, np.ndarray)):
                expected_array = np.asarray(expected_value)
                if expected_array.ndim == 0:
                    base_value = float(expected_array)
                else:
                    base_value = float(expected_array.reshape(-1)[churn_class_index])
            else:
                base_value = float(expected_value)

            explanation = shap.Explanation(
                values=values_for_churn,
                base_values=base_value,
                data=np.asarray(transformed_customer)[0],
                feature_names=feature_names,
            )

            fig, ax = plt.subplots(figsize=(10, 5))
            shap.plots.waterfall(explanation, max_display=10, show=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        except ImportError:
            st.info(
                "SHAP is not installed in this deployment yet. Add `shap` "
                "to requirements.txt and redeploy to enable explanations."
            )
        except Exception as exc:
            st.warning(
                "The prediction was successful, but the SHAP explanation "
                "could not be generated for this model artifact."
            )
            st.caption(str(exc))

st.divider()
st.caption(
    "Disclaimer: This application was developed for educational and "
    "portfolio demonstration purposes. It has not been validated for "
    "real-world banking decisions."
)
