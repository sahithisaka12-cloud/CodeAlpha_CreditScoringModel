
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
import os

# Step 1: Fetch the German Credit Dataset
print("Loading German Credit Dataset...")

credit_dataset = fetch_ucirepo(id=144)

# Step 2: Separate features and target
X = credit_dataset.data.features
y = credit_dataset.data.targets

# Step 3: Display first five records
print("\nFirst 5 Records:")
print(X.head())

# Step 4: Display dataset information
print("\nDataset Shape:")
print("Features:", X.shape)
print("Target:", y.shape)

print("\nDataset Information:")
X.info()

# Step 5: Check missing values
print("\nMissing Values:")
print(X.isnull().sum())

print("\nTotal Missing Values:", X.isnull().sum().sum())

# Step 6: Statistical summary
print("\nStatistical Summary:")
print(X.describe(include="all"))

# Step 7: Check target variable
print("\nTarget Variable:")
print(y.head())

print("\nCredit Risk Distribution:")
print(y.iloc[:, 0].value_counts())

# Step 8: Combine features and target
credit_data = pd.concat([X, y], axis=1)

# Step 9: Save dataset as CSV
os.makedirs("dataset", exist_ok=True)

credit_data.to_csv(
    "dataset/credit_data.csv",
    index=False
)

print("\nDataset successfully saved!")
print("File: dataset/credit_data.csv")

# Step 10: Visualize target distribution
plt.figure(figsize=(7, 5))

sns.countplot(
    x=y.columns[0],
    data=credit_data
)

plt.title("German Credit Risk Distribution")
plt.xlabel("Credit Risk Class")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("dataset/credit_distribution.png")
plt.show()
