
import os
import pandas as pd
import joblib

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR, "dataset", "credit_data.csv"
)

PROCESSED_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "processed_data.joblib"
)

# Correct Random Forest model filename
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest.joblib"
)

INPUT_PATH = os.path.join(
    BASE_DIR, "new_applicant.csv"
)


# =====================================
# 2. CHECK REQUIRED FILES
# =====================================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("Credit dataset not found!")

if not os.path.exists(PROCESSED_PATH):
    raise FileNotFoundError("Processed data file not found!")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Random Forest model not found!")


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

print("Loading trained model...")

processed_data = joblib.load(PROCESSED_PATH)

preprocessor = processed_data["preprocessor"]

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# =====================================
# 4. CREATE APPLICANT TEMPLATE
# =====================================

if not os.path.exists(INPUT_PATH):

    original_data = pd.read_csv(DATASET_PATH)

    applicant = original_data.drop(
        columns=["class"]
    ).iloc[[0]].copy()

    applicant.to_csv(INPUT_PATH, index=False)

    print("\nNew applicant template created!")
    print("File: new_applicant.csv")
    print("Edit the applicant details and run this script again.")

    raise SystemExit


# =====================================
# 5. LOAD APPLICANT DETAILS
# =====================================

applicant = pd.read_csv(INPUT_PATH)

required_columns = [
    f"Attribute{i}" for i in range(1, 21)
]

missing_columns = [
    col for col in required_columns
    if col not in applicant.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

applicant = applicant[required_columns].copy()


# =====================================
# 6. FEATURE ENGINEERING
# =====================================

applicant["Attribute2"] = pd.to_numeric(
    applicant["Attribute2"], errors="coerce"
)

applicant["Attribute5"] = pd.to_numeric(
    applicant["Attribute5"], errors="coerce"
)

# Credit duration in years
applicant["credit_duration_years"] = (
    applicant["Attribute2"] / 12
)

# Credit amount per month
duration = applicant["Attribute2"].replace(
    0, float("nan")
)

applicant["credit_amount_per_month"] = (
    applicant["Attribute5"] / duration
)

print("\nFeature engineering completed!")


# =====================================
# 7. DATA PREPROCESSING
# =====================================

applicant_processed = preprocessor.transform(
    applicant
)

print("Applicant data preprocessed successfully!")


# =====================================
# 8. PREDICT CREDIT RISK
# =====================================

predictions = model.predict(
    applicant_processed
)

probabilities = None

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(
        applicant_processed
    )


# =====================================
# 9. DISPLAY PREDICTION RESULTS
# =====================================

print("\n================================")
print("       CREDIT RISK RESULTS")
print("================================")

for i, prediction in enumerate(predictions):

    if prediction == 1:
        result = "Bad Risk"
    else:
        result = "Good Risk"

    print(f"\nApplicant {i + 1}")
    print("----------------------------")

    print("Credit Risk Prediction:", result)

    if probabilities is not None:

        bad_risk_index = list(
            model.classes_
        ).index(1)

        bad_risk_probability = probabilities[
            i, bad_risk_index
        ]

        print(
            "Estimated Bad Risk Probability: "
            f"{bad_risk_probability * 100:.2f}%"
        )

print("\nPrediction completed successfully!")
