
# ==================================================
# TASK 1: DATA CLEANING AND PREPROCESSING
# AI & ML INTERNSHIP - ELEVATE LABS
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.preprocessing import MinMaxScaler

# Create screenshots folder
os.makedirs("screenshots", exist_ok=True)

# --------------------------------------------------
# STEP 1: IMPORT DATASET
# --------------------------------------------------

df = pd.read_csv("Titanic-Dataset.csv")

print("\n========== ORIGINAL DATASET ==========")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# --------------------------------------------------
# STEP 2: HANDLE MISSING VALUES
# --------------------------------------------------

print("\n========== HANDLING MISSING VALUES ==========")

# Drop columns that are not useful for this analysis
# Cabin has many missing values
df.drop(columns=["Cabin", "Name", "Ticket", "PassengerId"],
        inplace=True)

# Fill numerical missing values using median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill categorical missing values using mode
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# --------------------------------------------------
# STEP 3: ENCODING CATEGORICAL VARIABLES
# --------------------------------------------------

print("\n========== CATEGORICAL ENCODING ==========")

# Convert categorical columns into numerical columns
df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True,
    dtype=int
)

print("\nDataset After Encoding:")
print(df.head())

print("\nNew Data Types:")
print(df.dtypes)

# --------------------------------------------------
# STEP 4: NORMALIZATION
# --------------------------------------------------

print("\n========== FEATURE SCALING ==========")

numerical_columns = ["Age", "SibSp", "Parch", "Fare"]

scaler = MinMaxScaler()

df[numerical_columns] = scaler.fit_transform(
    df[numerical_columns]
)

print("\nDataset After Normalization:")
print(df.head())

# --------------------------------------------------
# STEP 5: DETECT OUTLIERS USING BOXPLOT
# --------------------------------------------------

print("\n========== OUTLIER DETECTION ==========")

# Boxplot before removing outliers
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Fare"])
plt.title("Fare - Before Outlier Removal")
plt.savefig("screenshots/boxplot_before.png")
plt.show()

# Calculate IQR for Fare
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nLower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

# Remove outliers
original_rows = len(df)

df = df[
    (df["Fare"] >= lower_limit) &
    (df["Fare"] <= upper_limit)
]

removed_rows = original_rows - len(df)

print("\nOutliers Removed:", removed_rows)

# Boxplot after removing outliers
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Fare"])
plt.title("Fare - After Outlier Removal")
plt.savefig("screenshots/boxplot_after.png")
plt.show()

# --------------------------------------------------
# STEP 6: SAVE CLEANED DATASET
# --------------------------------------------------

df.to_csv("cleaned_titanic.csv", index=False)

print("\n========== FINAL RESULTS ==========")

print("\nFinal Dataset:")
print(df.head())

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nSUCCESS: DATA CLEANING COMPLETED!")
print("Cleaned dataset saved as cleaned_titanic.csv")
