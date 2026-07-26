# =====================================================
# IMPORT LIBRARIES
# =====================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# READ DATASET
# =====================================================

print("="*60)
print("STEP 1 : READ DATASET")
print("="*60)

df = pd.read_csv("employee_turnover.csv")

print("\nDataset Loaded Successfully")

print("\nFirst 5 Rows")
print(df.head())

print("\nShape of Dataset :", df.shape)

print("\nColumn Names")
print(df.columns)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows :", df.duplicated().sum())

# =====================================================
# CREATE X AND Y
# =====================================================

print("\n")
print("="*60)
print("STEP 2 : CREATE FEATURES (X) AND TARGET (Y)")
print("="*60)

X = df.drop("Employee_Turnover", axis=1)

Y = df["Employee_Turnover"]

print("\nFeatures (X)")
print(X.head())

print("\nTarget (Y)")
print(Y.head())

print("\nNumber of Features :", X.shape[1])

print("Number of Samples :", X.shape[0])

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

print("\n")
print("="*60)
print("STEP 3 : TRAIN TEST SPLIT")
print("="*60)

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42
)

print("Training Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

print("\nTraining Data Shape")
print(X_train.shape)

print("\nTesting Data Shape")
print(X_test.shape)

# =====================================================
# BASELINE MODEL
# =====================================================

print("\n")
print("="*60)
print("STEP 4 : BASELINE LOGISTIC REGRESSION")
print("="*60)

baseline = LogisticRegression(max_iter=200)

print("\nTraining the Model...")

baseline.fit(X_train, Y_train)

print("Model Training Completed.")

print("\nModel Coefficients")

for feature, coef in zip(X.columns, baseline.coef_[0]):
    print(feature, "=", round(coef,4))

print("\nIntercept =", round(baseline.intercept_[0],4))

print("\nPredicting Test Data...")

baseline_pred = baseline.predict(X_test)

print("\nFirst 10 Predictions")

print(baseline_pred[:10])

print("\nActual Values")

print(Y_test.values[:10])

accuracy = accuracy_score(Y_test, baseline_pred)

print("\nAccuracy =", accuracy)

print("\nConfusion Matrix")

cm = confusion_matrix(Y_test, baseline_pred)

print(cm)

print("\nClassification Report")

print(classification_report(Y_test, baseline_pred))

# =====================================================
# LASSO MODEL
# =====================================================

print("\n")
print("="*60)
print("STEP 5 : LOGISTIC REGRESSION WITH L1 (LASSO)")
print("="*60)

lasso = LogisticRegression(
    penalty="l1",
    solver="liblinear",
    C=0.5
)

print("\nTraining Lasso Model...")

lasso.fit(X_train, Y_train)

print("Training Completed.")

print("\nCoefficients")

for feature, coef in zip(X.columns, lasso.coef_[0]):
    print(feature, "=", round(coef,4))

print("\nIntercept =", round(lasso.intercept_[0],4))

lasso_pred = lasso.predict(X_test)

print("\nFirst 10 Predictions")

print(lasso_pred[:10])

accuracy = accuracy_score(Y_test, lasso_pred)

print("\nAccuracy =", accuracy)

print("\nConfusion Matrix")

print(confusion_matrix(Y_test, lasso_pred))

print("\nClassification Report")

print(classification_report(Y_test, lasso_pred))

# =====================================================
# RIDGE MODEL
# =====================================================

print("\n")
print("="*60)
print("STEP 6 : LOGISTIC REGRESSION WITH L2 (RIDGE)")
print("="*60)

ridge = LogisticRegression(
    penalty="l2",
    C=1,
    max_iter=200
)

print("\nTraining Ridge Model...")

ridge.fit(X_train, Y_train)

print("Training Completed.")

print("\nCoefficients")

for feature, coef in zip(X.columns, ridge.coef_[0]):
    print(feature, "=", round(coef,4))

print("\nIntercept =", round(ridge.intercept_[0],4))

ridge_pred = ridge.predict(X_test)

print("\nFirst 10 Predictions")

print(ridge_pred[:10])

accuracy = accuracy_score(Y_test, ridge_pred)

print("\nAccuracy =", accuracy)

print("\nConfusion Matrix")

print(confusion_matrix(Y_test, ridge_pred))

print("\nClassification Report")

print(classification_report(Y_test, ridge_pred))