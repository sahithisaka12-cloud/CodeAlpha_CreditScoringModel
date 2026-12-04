
import os
import joblib
import pandas as pd
import streamlit as st

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest.joblib"
)

PROCESSED_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "processed_data.joblib"
)

SAMPLE_PATH = os.path.join(
    BASE_DIR, "new_applicant.csv"
)

# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Scoring Model")
st.subheader("CodeAlpha Machine Learning Internship - Task 1")

st.write(
    "Predict credit risk using a trained "
    "Random Forest classification model."
)

st.info(
    "This project is for educational purposes. "
    "Predictions should not be used as the sole "
    "basis for real-world lending decisions."
)

# ==========================================
# 3. CHECK REQUIRED FILES
# ==========================================

if not os.path.exists(MODEL_PATH):
    st.error(
        "Random Forest model not found. "
        "Please run model_training.py first."
    )
    st.stop()

if not os.path.exists(PROCESSED_PATH):
    st.error(
        "Preprocessed data not found. "
        "Please run preprocessing.py first."
    )
    st.stop()

# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    processed_data = joblib.load(PROCESSED_PATH)

    preprocessor = processed_data["preprocessor"]

    return model, preprocessor


try:
    model, preprocessor = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

st.success("Random Forest model loaded successfully!")

# ==========================================
# 5. APPLICANT INPUT
# ==========================================

st.header("Applicant Information")

st.write(
    "Upload a CSV file containing the 20 original "
    "German Credit Dataset features (Attribute1 to Attribute20)."
)

uploaded_file = st.file_uploader(
    "Upload applicant CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        applicant = pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Unable to read CSV: {error}")
        st.stop()

elif os.path.exists(SAMPLE_PATH):

    applicant = pd.read_csv(SAMPLE_PATH)

    st.caption(
        "Using new_applicant.csv as the sample applicant. "
        "You can upload another CSV to test different applicants."
    )

else:
    st.warning(
        "Upload an applicant CSV to start prediction."
    )
    st.stop()

# ==========================================
# 6. VALIDATE INPUT COLUMNS
# ==========================================

required_columns = [
    f"Attribute{i}" for i in range(1, 21)
]

missing_columns = [
    col for col in required_columns
    if col not in applicant.columns
]

if missing_columns:
    st.error(
        f"Missing required columns: {missing_columns}"
    )
    st.stop()

applicant = applicant[required_columns].copy()

if applicant.empty:
    st.error("The uploaded CSV contains no applicant records.")
    st.stop()

# ==========================================
# 7. EDIT APPLICANT DATA
# ==========================================

st.subheader("Review Applicant Details")

edited_applicant = st.data_editor(
    applicant,
    num_rows="fixed",
    use_container_width=True
)

# ==========================================
# 8. FEATURE ENGINEERING
# ==========================================

def prepare_applicant(data):

    data = data.copy()

    data["credit_duration_years"] = (
        pd.to_numeric(
            data["Attribute2"], errors="coerce"
        ) / 12
    )

    duration = pd.to_numeric(
        data["Attribute2"], errors="coerce"
    ).replace(0, float("nan"))

    amount = pd.to_numeric(
        data["Attribute5"], errors="coerce"
    )

    data["credit_amount_per_month"] = (
        amount / duration
    )

    return data

# ==========================================
# 9. PREDICT CREDIT RISK
# ==========================================

if st.button(
    "Predict Credit Risk",
    type="primary",
    use_container_width=True
):

    try:

        input_data = prepare_applicant(
            edited_applicant
        )

        transformed_data = preprocessor.transform(
            input_data
        )

        predictions = model.predict(
            transformed_data
        )

        probabilities = model.predict_proba(
            transformed_data
        )

        # The preprocessing script maps:
        # 0 = Good Risk
        # 1 = Bad Risk

        st.header("Prediction Results")

        for index, prediction in enumerate(predictions):

            st.divider()

            st.subheader(
                f"Applicant {index + 1}"
            )

            bad_probability = probabilities[
                index,
                list(model.classes_).index(1)
            ]

            good_probability = 1 - bad_probability

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 0:

                    st.success("GOOD CREDIT RISK")

                else:

                    st.error("BAD CREDIT RISK")

            with col2:

                st.metric(
                    "Estimated Bad Risk Probability",
                    f"{bad_probability * 100:.2f}%"
                )

            st.progress(
                float(bad_probability),
                text="Estimated probability of bad credit risk"
            )

            st.write(
                f"Good Risk Probability: "
                f"{good_probability * 100:.2f}%"
            )

            st.write(
                f"Bad Risk Probability: "
                f"{bad_probability * 100:.2f}%"
            )

        # ==================================
        # 10. DOWNLOAD RESULTS
        # ==================================

        results = edited_applicant.copy()

        results["Predicted_Credit_Risk"] = [
            "Good Risk" if value == 0 else "Bad Risk"
            for value in predictions
        ]

        results["Bad_Risk_Probability"] = [
            float(probabilities[index,
                list(model.classes_).index(1)])
            for index in range(len(predictions))
        ]

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Prediction Results",
            data=csv_data,
            file_name="credit_risk_predictions.csv",
            mime="text/csv"
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )

# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Developed by Saka Sahithi | "
    "CodeAlpha Machine Learning Internship"
)
