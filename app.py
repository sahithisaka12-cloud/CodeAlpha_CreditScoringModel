
import os
import joblib
import streamlit as st
import pandas as pd

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "credit_data.csv")
PROCESSED_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "processed_data.joblib"
)
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest.joblib")

# Page configuration
st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Scoring System")
st.write("Predict credit risk using a trained Machine Learning model.")

# Load model and preprocessing pipeline
@st.cache_resource
def load_resources():
    model = joblib.load(MODEL_PATH)
    processed_data = joblib.load(PROCESSED_PATH)
    preprocessor = processed_data["preprocessor"]
    return model, preprocessor

try:
    model, preprocessor = load_resources()
    dataset = pd.read_csv(DATA_PATH)
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()

# Original input features
feature_columns = [
    column for column in dataset.columns if column != "class"
]

# Identify categorical and numerical columns
categorical_columns = dataset[feature_columns].select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = [
    column for column in feature_columns
    if column not in categorical_columns
]

st.subheader("Applicant Information")
st.info("Enter the applicant details below and click Predict Credit Risk.")

# Create input form
with st.form("credit_form"):
    input_data = {}

    left, right = st.columns(2)

    for index, column in enumerate(feature_columns):
        container = left if index % 2 == 0 else right

        with container:
            if column in categorical_columns:
                options = sorted(
                    dataset[column].dropna().astype(str).unique().tolist()
                )
                input_data[column] = st.selectbox(
                    column,
                    options=options
                )
            else:
                minimum = float(dataset[column].min())
                maximum = float(dataset[column].max())
                default = float(dataset[column].median())

                input_data[column] = st.number_input(
                    column,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=1.0
                )

    submitted = st.form_submit_button("Predict Credit Risk")

if submitted:
    try:
        applicant = pd.DataFrame([input_data], columns=feature_columns)

        # Apply the same feature engineering used during training
        applicant["credit_duration_years"] = applicant["Attribute2"] / 12

        duration = applicant["Attribute2"].replace(0, float("nan"))
        applicant["credit_amount_per_month"] = (
            applicant["Attribute5"] / duration
        )

        # Apply fitted preprocessing and predict
        transformed_data = preprocessor.transform(applicant)

        prediction = int(model.predict(transformed_data)[0])
        probabilities = model.predict_proba(transformed_data)[0]

        bad_risk_probability = float(probabilities[1]) * 100

        st.subheader("Prediction Result")

        if prediction == 0:
            st.success("Predicted Credit Risk: Good Risk")
        else:
            st.error("Predicted Credit Risk: Bad Risk")

        st.metric(
            "Estimated Bad Risk Probability",
            f"{bad_risk_probability:.2f}%"
        )

        st.caption(
            "This is an educational ML project. The prediction is an "
            "estimate and should not be used as the sole basis for "
            "real-world lending decisions."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
