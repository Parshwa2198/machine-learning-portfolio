# ==========================================
# Import Libraries
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import *

# ==========================================
# Load Dataset
# ==========================================

iris = pd.read_csv("Iris.csv")

print(iris.head())

# ==========================================
# Remove ID Column
# ==========================================

iris = iris.drop("Id", axis=1)

# ==========================================
# Features (X) and Target (y)
# ==========================================

X = iris.drop("Species", axis=1)
y = iris["Species"]

# ==========================================
# Split Dataset
# 50% Training
# 50% Testing
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42
)

# ==========================================
# Scale Data
# (Needed for KNN and Logistic Regression)
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# Logistic Regression
# ==========================================

lr = LogisticRegression(max_iter=200)

lr.fit(X_train_scaled, y_train)

lr_pred = lr.predict(X_test_scaled)

# ==========================================
# KNN
# ==========================================

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

knn_pred = knn.predict(X_test_scaled)

# ==========================================
# Naive Bayes
# (Scaling not required)
# ==========================================

nb = GaussianNB()

nb.fit(X_train, y_train)

nb_pred = nb.predict(X_test)

# ==========================================
# Print Results
# ==========================================

print("\n========== Logistic Regression ==========")

print("Accuracy :", accuracy_score(y_test, lr_pred))
print("Precision :", precision_score(y_test, lr_pred, average="weighted"))
print("Recall :", recall_score(y_test, lr_pred, average="weighted"))
print("F1 Score :", f1_score(y_test, lr_pred, average="weighted"))
print("Confusion Matrix")
print(confusion_matrix(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

print("\n========== KNN ==========")

print("Accuracy :", accuracy_score(y_test, knn_pred))
print("Precision :", precision_score(y_test, knn_pred, average="weighted"))
print("Recall :", recall_score(y_test, knn_pred, average="weighted"))
print("F1 Score :", f1_score(y_test, knn_pred, average="weighted"))
print("Confusion Matrix")
print(confusion_matrix(y_test, knn_pred))
print(classification_report(y_test, knn_pred))

print("\n========== Naive Bayes ==========")

print("Accuracy :", accuracy_score(y_test, nb_pred))
print("Precision :", precision_score(y_test, nb_pred, average="weighted"))
print("Recall :", recall_score(y_test, nb_pred, average="weighted"))
print("F1 Score :", f1_score(y_test, nb_pred, average="weighted"))
print("Confusion Matrix")
print(confusion_matrix(y_test, nb_pred))
print(classification_report(y_test, nb_pred))

# ==========================================
# Comparison Table
# ==========================================

results = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "KNN",
        "Naive Bayes"
    ],

    "Accuracy": [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, knn_pred),
        accuracy_score(y_test, nb_pred)
    ],

    "Precision": [
        precision_score(y_test, lr_pred, average="weighted"),
        precision_score(y_test, knn_pred, average="weighted"),
        precision_score(y_test, nb_pred, average="weighted")
    ],

    "Recall": [
        recall_score(y_test, lr_pred, average="weighted"),
        recall_score(y_test, knn_pred, average="weighted"),
        recall_score(y_test, nb_pred, average="weighted")
    ],

    "F1 Score": [
        f1_score(y_test, lr_pred, average="weighted"),
        f1_score(y_test, knn_pred, average="weighted"),
        f1_score(y_test, nb_pred, average="weighted")
    ]

})

print("\n========== Model Comparison ==========")
print(results)

# ==========================================
# Best Model
# ==========================================

best_accuracy = results["Accuracy"].max()

best_models = results[results["Accuracy"] == best_accuracy]

print("\n========== Best Model ==========")
print(best_models)