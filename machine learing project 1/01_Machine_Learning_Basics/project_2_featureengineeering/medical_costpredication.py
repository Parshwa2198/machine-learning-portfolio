"""
===============================================================================
PROJECT: Medical Insurance Cost Prediction using Linear Regression
===============================================================================

Author: Hetansh Bhavsar

Project Type:
Supervised Machine Learning - Regression Analysis

Project Description:
This project predicts individual medical insurance charges using the
Linear Regression algorithm. The objective is to understand how different
personal and lifestyle factors influence insurance costs and to evaluate
how feature engineering improves model performance.

Project Workflow:

1. Load the medical insurance dataset using Pandas.

2. Perform Exploratory Data Analysis (EDA) by visualizing the relationship
   between Body Mass Index (BMI) and medical insurance charges using
   Seaborn scatter plots.

3. Build a baseline Linear Regression model using the following features:
      - Age
      - Sex
      - BMI
      - Children
      - Smoker

4. Encode categorical variables (Sex and Smoker) into numerical values
   so they can be used by the machine learning model.

5. Split the dataset into Training (80%) and Testing (20%) datasets.

6. Train a Linear Regression model and predict insurance charges for
   unseen test data.

7. Compare Actual vs Predicted values and visualize the predictions
   using scatter plots.

8. Evaluate model performance using:
      - R² Score
      - Adjusted R² Score

9. Apply Feature Engineering by converting the 'Region' categorical
   feature into numerical dummy variables using One-Hot Encoding.

10. Retrain the model and compare its performance with the baseline model
    to determine whether adding regional information improves prediction
    accuracy.

11. Create Interaction Features:
        - Age × Smoker
        - BMI × Smoker

    These engineered features help the model learn whether smoking has
    different effects depending on age or BMI.

12. Train a third model using the interaction features and evaluate
    its performance.

13. Compare all models to determine which feature set provides the
    best predictive performance.

14. Detect Underfitting and Overfitting by comparing the R² Score
    on the training dataset and testing dataset.

Learning Objectives:
- Data Preprocessing
- Exploratory Data Analysis (EDA)
- Data Visualization
- Feature Engineering
- One-Hot Encoding
- Interaction Feature Creation
- Linear Regression
- Model Training and Prediction
- Regression Evaluation Metrics
- Model Comparison
- Underfitting and Overfitting Analysis

Libraries Used:
- Pandas
- NumPy
- Seaborn
- Matplotlib
- Scikit-learn

===============================================================================
"""


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# =====================================================
# READ THE DATASET
# =====================================================

insurance_data = pd.read_csv("insurance.csv")

print("First 5 Rows of the Dataset")
print(insurance_data.head())

# =====================================================
# DATA VISUALIZATION
# =====================================================

sns.scatterplot(
    data=insurance_data,
    x="bmi",
    y="charges",
    hue="smoker"
)

plt.title("BMI vs Medical Charges")
plt.xlabel("BMI")
plt.ylabel("Medical Charges")
plt.show()

# =====================================================
# MODEL 1 (WITHOUT REGION)
# =====================================================

print("\n==============================")
print("MODEL 1 : WITHOUT REGION")
print("==============================")

# Features
X = insurance_data.drop(columns=["charges", "region"])

# Target
Y = insurance_data["charges"]

# Convert categorical columns into numerical values
X["sex"] = X["sex"].map({"female": 1, "male": 0})
X["smoker"] = X["smoker"].map({"yes": 1, "no": 0})

print("\nEncoded Features")
print(X.head())

# Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# Train Model
model = LinearRegression()
model.fit(X_train, Y_train)

print("\nModel Trained Successfully!")

# Prediction
Y_pred = model.predict(X_test)

# Compare Actual vs Predicted
comparison = pd.DataFrame({
    "Actual Charges": Y_test.values,
    "Predicted Charges": Y_pred
})

comparison["Difference"] = (
    comparison["Actual Charges"] -
    comparison["Predicted Charges"]
)

print("\nActual vs Predicted")
print(comparison.head(10))

# Scatter Plot
plt.figure(figsize=(8,6))

plt.scatter(Y_test, Y_pred)

plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    color="red",
    linewidth=2
)

plt.title("Actual vs Predicted")
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")

plt.show()

# Model Evaluation
r2_model1 = r2_score(Y_test, Y_pred)

n = X_test.shape[0]
p = X_test.shape[1]

adjusted_r2_model1 = 1 - (
    ((1 - r2_model1) * (n - 1))
    / (n - p - 1)
)

print("\nModel 1 Performance")
print("R² Score          :", round(r2_model1, 4))
print("Adjusted R² Score :", round(adjusted_r2_model1, 4))

# =====================================================
# FEATURE ENGINEERING (ADD REGION)
# =====================================================

print("\n==============================")
print("MODEL 2 : WITH REGION")
print("==============================")

# Features
X = insurance_data.drop(columns=["charges"])

# Target
Y = insurance_data["charges"]

# Convert Region into Dummy Variables
X = pd.get_dummies(
    X,
    columns=["region"],
    drop_first=False,
    dtype=int
)

# Encode Binary Columns
X["sex"] = X["sex"].map({"female": 1, "male": 0})
X["smoker"] = X["smoker"].map({"yes": 1, "no": 0})

print("\nFeature Engineered Dataset")
print(X.head())

# Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)

# Model Evaluation
r2_model2 = r2_score(Y_test, Y_pred)

n = X_test.shape[0]
p = X_test.shape[1]

adjusted_r2_model2 = 1 - (
    ((1 - r2_model2) * (n - 1))
    / (n - p - 1)
)

print("\nModel 2 Performance")
print("R² Score          :", round(r2_model2, 4))
print("Adjusted R² Score :", round(adjusted_r2_model2, 4))

# =====================================================
# FINAL COMPARISON
# =====================================================

comparison_table = pd.DataFrame({
    "Model": [
        "Without Region",
        "With Region"
    ],
    "R² Score": [
        round(r2_model1, 4),
        round(r2_model2, 4)
    ],
    "Adjusted R²": [
        round(adjusted_r2_model1, 4),
        round(adjusted_r2_model2, 4)
    ]
})

print("\n========================================")
print("FINAL MODEL COMPARISON")
print("========================================")
print(comparison_table)

if adjusted_r2_model2 > adjusted_r2_model1:
    print("\nConclusion:")
    print("Feature Engineering improved the model.")
else:
    print("\nConclusion:")
    print("Feature Engineering did not improve the model significantly.")
# =====================================================
# MODEL 3 : INTERACTION FEATURES
# =====================================================

print("\n==============================")
print("MODEL 3 : INTERACTION FEATURES")
print("==============================")

# Create Interaction Features
X["age_smoker"] = X["age"] * X["smoker"]
X["bmi_smoker"] = X["bmi"] * X["smoker"]

print("\nDataset with Interaction Features")
print(X.head())

# Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()

model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)

# R² Score
r2_model3 = r2_score(Y_test, Y_pred)

# Adjusted R²
n = X_test.shape[0]
p = X_test.shape[1]

adjusted_r2_model3 = 1 - (
    ((1 - r2_model3) * (n - 1))
    / (n - p - 1)
)

# =====================================================
# UNDERFITTING & OVERFITTING CHECK
# =====================================================

print("\n==============================")
print("UNDERFITTING / OVERFITTING CHECK")
print("==============================")

# Predict Training Data
Y_train_pred = model.predict(X_train)

# Training R² Score
r2_train = r2_score(Y_train, Y_train_pred)

# Testing R² Score
r2_test = r2_score(Y_test, Y_pred)

print("Training Data R² :", round(r2_train, 4))
print("Testing Data R²  :", round(r2_test, 4))

# Check Model Performance
if r2_train < 0.70 and r2_test < 0.70:
    print("\nModel is UNDERFITTING.")
    print("Reason: Both training and testing accuracy are low.")

elif (r2_train - r2_test) > 0.10:
    print("\nModel is OVERFITTING.")
    print("Reason: Training accuracy is much higher than testing accuracy.")

else:
    print("\nModel is WELL FITTED.")
    print("Reason: Training and testing scores are close.")