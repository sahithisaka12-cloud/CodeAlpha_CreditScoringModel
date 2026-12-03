# Credit Scoring Model – CodeAlpha Internship Task 1

## Project Overview
This project predicts an individual's credit risk using machine learning classification algorithms. It classifies applicants as **Good Risk** or **Bad Risk** based on financial information from the German Credit Risk Dataset.

## Objective
To develop a credit scoring model using historical financial data and evaluate its performance using classification metrics.

## Dataset
- **Name:** German Credit Risk Dataset
- **Source:** UCI Machine Learning Repository
- **Records:** 1,000
- **Input features:** 20
- **Target:** Good Risk / Bad Risk

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- UCI Machine Learning Repository

## Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree
3. Random Forest

## Project Workflow
1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Feature engineering
4. Encoding categorical features and scaling numerical features
5. Training three classification models
6. Model evaluation and comparison
7. Credit risk prediction for a new applicant

## Feature Engineering
Two additional features were created:
- Credit duration in years
- Credit amount per month

## Model Evaluation

The following results were obtained during model training:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 75.50% | 56.32% | 81.67% | 66.67% | 0.8071 |
| Decision Tree | 67.50% | 45.90% | 46.67% | 46.28% | 0.6155 |
| Random Forest | 78.50% | 64.41% | 63.33% | 63.87% | 0.8011 |

Random Forest achieved the highest accuracy in this evaluation. Logistic Regression achieved the highest recall and ROC-AUC.

## Prediction Example
The prediction script was tested successfully.

- **Predicted Credit Risk:** Good Risk
- **Estimated Bad Risk Probability:** 4.50%

## How to Run the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Load and explore the dataset
```bash
python credit_scoring.py
```

### 3. Preprocess the dataset
```bash
python preprocessing.py
```

### 4. Train and evaluate the models
```bash
python model_training.py
```

### 5. Predict credit risk
```bash
python predict_credit.py
```

## Project Structure
```text
CodeAlpha_CreditScoringModel/
│
├── dataset/
│   ├── credit_data.csv
│   └── processed/
│       └── processed_data.joblib
│
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── model_comparison.csv
│   ├── roc_curve_comparison.png
│   └── confusion matrix images
│
├── credit_scoring.py
├── preprocessing.py
├── model_training.py
├── predict_credit.py
├── new_applicant.csv
├── requirements.txt
└── README.md
```

## Disclaimer
This project is developed for educational purposes as part of the CodeAlpha Machine Learning Internship. Its predictions are based on a sample dataset and should not be used as the sole basis for real-world lending decisions.

## Author
Saka Sahithi

**Internship:** CodeAlpha – Machine Learning