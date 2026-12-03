
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# Step 1: Set project paths
base_dir = os.path.dirname(os.path.abspath(__file__))

processed_path = os.path.join(
    base_dir, "dataset", "processed", "processed_data.joblib"
)

model_dir = os.path.join(base_dir, "models")
os.makedirs(model_dir, exist_ok=True)

# Step 2: Load preprocessed data
data = joblib.load(processed_path)

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("Preprocessed data loaded successfully!")

# Step 3: Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )
}

results = []
trained_models = {}

# Step 4: Train and evaluate each model
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = model

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Good Risk", "Bad Risk"],
        zero_division=0
    ))

    # Save confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Good Risk", "Bad Risk"]
    )

    display.plot(cmap="Blues")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        os.path.join(model_dir, f"{filename}_confusion_matrix.png")
    )
    plt.close()

    # Save trained model
    joblib.dump(
        model,
        os.path.join(model_dir, f"{filename}.joblib")
    )

# Step 5: Compare model performance
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.round(4).to_string(index=False))

# Save results
results_df.to_csv(
    os.path.join(model_dir, "model_comparison.csv"),
    index=False
)

# Step 6: Plot ROC curves
plt.figure(figsize=(8, 6))

ax = plt.gca()

for name, model in trained_models.items():
    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=name,
        ax=ax
    )

plt.title("ROC Curve Comparison")
plt.tight_layout()

plt.savefig(
    os.path.join(model_dir, "roc_curve_comparison.png")
)
plt.close()

print("\nAll models trained successfully!")
print("Trained models and evaluation results saved in models/")
