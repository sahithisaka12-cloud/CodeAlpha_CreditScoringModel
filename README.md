
# 💳 Credit Scoring Model – CodeAlpha Internship Task 1

## 📌 Project Overview

This project predicts an individual's creditworthiness using Machine Learning classification algorithms.

The model classifies loan applicants into:

- Good Credit Risk
- Bad Credit Risk

The project uses the German Credit Risk Dataset from the UCI Machine Learning Repository.

## 🎯 Objective

To develop a Credit Scoring Model using historical financial data and evaluate its performance using classification metrics.

## 📊 Dataset

- Dataset: German Credit Risk Dataset
- Source: UCI Machine Learning Repository
- Total Records: 1,000
- Original Input Features: 20
- Target Variable: Credit Risk Class

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- UCI ML Repository

## 🤖 Machine Learning Algorithms

Three classification algorithms are implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

## ⚙️ Project Workflow

1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Feature engineering
4. Handling missing values
5. Categorical feature encoding
6. Numerical feature scaling
7. Model training
8. Model evaluation and comparison
9. New applicant credit risk prediction
10. Interactive web application using Streamlit

## 🧮 Feature Engineering

Two additional features are created:

- Credit Duration in Years
- Credit Amount Per Month

## 📈 Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

### Reported Model Results

| Algorithm | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 75.50% | 0.8071 |
| Decision Tree | 67.50% | 0.6155 |
| Random Forest | 78.50% | 0.8011 |

Random Forest achieved the highest reported accuracy.

These results are from the previous model evaluation and should be updated if the models are retrained.

## 📂 Project Structure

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
├── app.py
├── new_applicant.csv
├── requirements.txt
├── README.md
└── LICENSE
```

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/sahithisaka12-cloud/CodeAlpha_CreditScoringModel.git
```

### Step 2: Open Project Directory

```bash
cd CodeAlpha_CreditScoringModel
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Load the Dataset

```bash
python credit_scoring.py
```

### Step 5: Perform Data Preprocessing

```bash
python preprocessing.py
```

### Step 6: Train and Evaluate Models

```bash
python model_training.py
```

### Step 7: Predict New Applicant Credit Risk

```bash
python predict_credit.py
```

### Step 8: Launch the Web Application

```bash
streamlit run app.py
```

## 🌐 Web Application Features

The Streamlit application provides:

- Applicant CSV upload
- Applicant information review and editing
- Credit risk prediction
- Good Risk and Bad Risk classification
- Bad Risk probability
- Downloadable prediction results

## ⚠️ Disclaimer

This project is developed for educational purposes as part of the CodeAlpha Machine Learning Internship.

The model uses a sample dataset and should not be used as the sole basis for real-world financial or lending decisions.

## 👩‍💻 Author

**Saka Sahithi**

CodeAlpha – Machine Learning Internship

**Project:** Credit Scoring Model – Task 1
