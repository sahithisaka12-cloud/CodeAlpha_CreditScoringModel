
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Step 1: Load dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "dataset", "credit_data.csv")

data = pd.read_csv(csv_path)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Step 2: Separate features and target
X = data.drop(columns=["class"]).copy()

# Convert target into integer format
y = pd.to_numeric(data["class"]).astype(int)

# 1 = Good Risk (0)
# 2 = Bad Risk (1)
y = y.map({1: 0, 2: 1})

if y.isnull().any():
    raise ValueError("Unexpected target class found!")

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

# Step 3: Feature Engineering

# Credit duration converted into years
X["credit_duration_years"] = X["Attribute2"] / 12

# Average requested credit amount per month
X["credit_amount_per_month"] = (
    X["Attribute5"] / X["Attribute2"].replace(0, np.nan)
)

print("\nNew Engineered Features:")
print(
    X[[
        "credit_duration_years",
        "credit_amount_per_month"
    ]].head()
)

print("\nUpdated Feature Shape:", X.shape)

# Step 4: Identify numerical and categorical columns
numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_columns)

print("\nCategorical Features:")
print(categorical_columns)

# Step 5: Create numerical preprocessing pipeline
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Step 6: Create categorical preprocessing pipeline
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Step 7: Combine both pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# Step 8: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Step 9: Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data using the same fitted preprocessor
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

# Step 10: Save preprocessing results
output_dir = os.path.join(base_dir, "dataset", "processed")
os.makedirs(output_dir, exist_ok=True)

joblib.dump(
    {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns
    },
    os.path.join(output_dir, "processed_data.joblib")
)

print("\nData preprocessing completed successfully!")
print("Processed data saved in dataset/processed/")
