
import os
import joblib
import streamlit as st
import pandas as pd

# --------------------------------
# 1. Project file paths
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "credit_data.csv"
)

PROCESSED_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "processed_data.joblib"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest.joblib"
)


# --------------------------------
# 2. Streamlit page configuration
# --------------------------------

st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Scoring System")
st.markdown(
    "### Machine Learning Based Credit Risk Prediction"
)

st.write(
    "Enter applicant details below to predict their credit risk."
)


# --------------------------------
# 3. Load model and preprocessing
# --------------------------------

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


# --------------------------------
# 4. Identify input features
# --------------------------------

feature_columns = [
    column for column in dataset.columns
    if column != "class"
]

# Identify categorical columns without the deprecated
# select_dtypes(include=["object"]) behavior.

categorical_columns = [
    column
    for column in feature_columns
    if (
        dataset[column].dtype == "object"
        or isinstance(dataset[column].dtype, pd.StringDtype)
    )
]

numerical_columns = [
    column
    for column in feature_columns
    if column not in categorical_columns
]


# --------------------------------
# 5. Applicant information form
# --------------------------------

st.subheader("👤 Applicant Information")

st.info(
    "Fill in the applicant details and click the "
    "'Predict Credit Risk' button."
)

with st.form("credit_form"):

    input_data = {}

    left_column, right_column = st.columns(2)

    for index, column in enumerate(feature_columns):

        current_column = (
            left_column if index % 2 == 0
            else right_column
        )

        with current_column:

            if column in categorical_columns:

                options = sorted(
                    dataset[column]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                input_data[column] = st.selectbox(
                    column,
                    options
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

    submitted = st.form_submit_button(
        "🔍 Predict Credit Risk",
        use_container_width=True
    )


# --------------------------------
# 6. Prediction
# --------------------------------

if submitted:

    try:

        applicant = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Feature engineering (same as training)

        applicant["credit_duration_years"] = (
            applicant["Attribute2"] / 12
        )

        duration = applicant["Attribute2"].replace(
            0, float("nan")
        )

        applicant["credit_amount_per_month"] = (
            applicant["Attribute5"] / duration
        )

        # Apply trained preprocessing

        transformed_data = preprocessor.transform(
            applicant
        )

        # Predict credit risk

        prediction = int(
            model.predict(transformed_data)[0]
        )

        probabilities = model.predict_proba(
            transformed_data
        )[0]

        bad_risk_probability = (
            float(probabilities[1]) * 100
        )

        # Display result

        st.divider()
        st.subheader("📊 Prediction Result")

        if prediction == 0:

            st.success(
                "✅ Predicted Credit Risk: GOOD RISK"
            )

        else:

            st.error(
                "⚠️ Predicted Credit Risk: BAD RISK"
            )

        st.metric(
            label="Estimated Bad Risk Probability",
            value=f"{bad_risk_probability:.2f}%"
        )

        st.caption(
            "Note: This project is developed for educational "
            "purposes. Predictions are model estimates and "
            "should not be used as the sole basis for "
            "real-world lending decisions."
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# --------------------------------
# 7. Footer
# --------------------------------

st.divider()

st.caption(
    "CodeAlpha Machine Learning Internship | "
    "Credit Scoring Model"
)
