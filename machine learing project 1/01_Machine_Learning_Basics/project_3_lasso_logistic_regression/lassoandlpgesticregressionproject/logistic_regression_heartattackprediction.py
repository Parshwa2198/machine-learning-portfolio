"""
===============================================================================
                        HEART DISEASE PREDICTION USING
             LOGISTIC REGRESSION AND K-NEAREST NEIGHBORS (KNN)

Project     : Heart Disease Prediction
Repository  : Machine Learning Portfolio
Dataset     : UCI Heart Disease Dataset
Language    : Python 3.x
IDE         : PyCharm
Libraries   : Pandas, NumPy, Scikit-learn

-------------------------------------------------------------------------------
Project Description
-------------------------------------------------------------------------------
Heart disease is one of the leading causes of death worldwide. Early prediction
can help healthcare professionals identify high-risk patients and provide
timely treatment.

This project builds two supervised machine learning models to predict whether
a patient is likely to have heart disease based on clinical attributes.

The project compares the performance of:

• Logistic Regression
• K-Nearest Neighbors (KNN)

The comparison is performed before and after feature standardization to
demonstrate how scaling influences model performance.

-------------------------------------------------------------------------------
Project Workflow
-------------------------------------------------------------------------------
1. Import required libraries
2. Load the Heart Disease dataset
3. Perform Exploratory Data Inspection
4. Separate Features and Target Variable
5. Split the dataset into Training and Testing sets
6. Train Logistic Regression model
7. Evaluate Logistic Regression
8. Standardize the dataset
9. Retrain Logistic Regression
10. Compare both Logistic Regression models
11. Train K-Nearest Neighbors model
12. Tune KNN using GridSearchCV
13. Evaluate KNN performance
14. Compare model performance

-------------------------------------------------------------------------------
Evaluation Metrics
-------------------------------------------------------------------------------
• Accuracy
• Precision
• Recall
• F1 Score
• Confusion Matrix
• Classification Report

===============================================================================
"""



import pandas as pd

# Logistic Regression
from sklearn.linear_model import LogisticRegression

# Train Test Split
from sklearn.model_selection import train_test_split

# Standardization
from sklearn.preprocessing import StandardScaler

# Evaluation Metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================
# READ DATASET
# ============================================

heart_df = pd.read_csv("heart.csv")

print("=" * 60)
print("First 5 Rows")
print("=" * 60)
print(heart_df.head())

# ============================================
# FEATURES AND TARGET
# ============================================

X = heart_df.drop(columns=["target"])
Y = heart_df["target"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42
)

# ==========================================================
# MODEL 1 : WITHOUT STANDARDIZATION
# ==========================================================

print("\n")
print("=" * 60)
print("MODEL 1 : WITHOUT STANDARDIZATION")
print("=" * 60)

model1 = LogisticRegression(max_iter=1000)

model1.fit(X_train, Y_train)

Y_pred1 = model1.predict(X_test)

accuracy1 = accuracy_score(Y_test, Y_pred1)
precision1 = precision_score(Y_test, Y_pred1)
recall1 = recall_score(Y_test, Y_pred1)
f11 = f1_score(Y_test, Y_pred1)

print("Accuracy :", round(accuracy1, 4))
print("Precision:", round(precision1, 4))
print("Recall   :", round(recall1, 4))
print("F1 Score :", round(f11, 4))

print("\nConfusion Matrix")
print(confusion_matrix(Y_test, Y_pred1))

print("\nClassification Report")
print(classification_report(Y_test, Y_pred1))

# ==========================================================
# MODEL 2 : WITH STANDARDIZATION
# ==========================================================

print("\n")
print("=" * 60)
print("MODEL 2 : WITH STANDARDIZATION")
print("=" * 60)

# Create StandardScaler Object
scaler = StandardScaler()

# Learn Mean and Standard Deviation from Training Data
X_train_scaled = scaler.fit_transform(X_train)

# Apply SAME Mean and Standard Deviation to Test Data
X_test_scaled = scaler.transform(X_test)

model2 = LogisticRegression(max_iter=1000)

model2.fit(X_train_scaled, Y_train)

Y_pred2 = model2.predict(X_test_scaled)

accuracy2 = accuracy_score(Y_test, Y_pred2)
precision2 = precision_score(Y_test, Y_pred2)
recall2 = recall_score(Y_test, Y_pred2)
f12 = f1_score(Y_test, Y_pred2)

print("Accuracy :", round(accuracy2, 4))
print("Precision:", round(precision2, 4))
print("Recall   :", round(recall2, 4))
print("F1 Score :", round(f12, 4))

print("\nConfusion Matrix")
print(confusion_matrix(Y_test, Y_pred2))

print("\nClassification Report")
print(classification_report(Y_test, Y_pred2))

# ==========================================================
# FINAL COMPARISON
# ==========================================================

comparison = pd.DataFrame({

    "Method": [
        "Without Standardization",
        "With Standardization"
    ],

    "Accuracy": [
        round(accuracy1, 4),
        round(accuracy2, 4)
    ],

    "Precision": [
        round(precision1, 4),
        round(precision2, 4)
    ],

    "Recall": [
        round(recall1, 4),
        round(recall2, 4)
    ],

    "F1 Score": [
        round(f11, 4),
        round(f12, 4)
    ]

})

print("\n")
print("=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

print(comparison)

from sklearn.metrics import precision_score,accuracy_score,recall_score,f1_score,confusion_matrix,classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
heart_df= pd.read_csv("heart.csv")
X= heart_df.drop(columns=["target"])
Y = heart_df["target"]
X_train, X_test, Y_train, Y_test = train_test_split(
    X,Y,test_size=0.20,random_state=42
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_classifier = KNeighborsClassifier(n_neighbors=5)
knn_classifier.fit(X_train_scaled, Y_train)
Y_pred2 = knn_classifier.predict(X_test_scaled)
print("Accuracy :", round(accuracy_score(Y_test, Y_pred2), 4))
print("Precision :", round(precision_score(Y_test, Y_pred2), 4))
print("Recall   :", round(recall_score(Y_test, Y_pred2), 4))

from sklearn.model_selection import GridSearchCV
classifier=KNeighborsClassifier()
param_grid = {"n_neighbors":[3,5,7,9]}
classifierCV=GridSearchCV(estimator=classifier,param_grid=param_grid,cv=5,scoring="recall")
classifierCV.fit(X_train,Y_train)
y_pred =knn_classifier.predict(X_test_scaled)
print("recall score:", recall_score(Y_test, y_pred))
print("accuracy score:", accuracy_score(Y_test, y_pred))
print("precision score:", precision_score(Y_test, y_pred))
res=pd.DataFrame(classifierCV.cv_results_)

print(res[["param_n_neighbors","mean_test_score",]])
print(classifierCV.best_params_)
print(res)