# ==========================
# Import Libraries
# ==========================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# ==========================
# Load Dataset
# ==========================

iris = pd.read_csv("Iris.csv")

print(iris.head())

# ==========================
# Remove ID Column
# ==========================

iris = iris.drop("Id", axis=1)

# ==========================
# Features and Target
# ==========================

X = iris.drop("Species", axis=1)

y = iris["Species"]

# ==========================
# Train Test Split
# 50% Train
# 50% Test
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42
)

# ==========================
# Feature Scaling
# ==========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# ===================================================
# 1. KNN
# ===================================================

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

knn_pred = knn.predict(X_test_scaled)

print("========== KNN ==========")

print("Accuracy :", accuracy_score(y_test, knn_pred))

print("Precision :", precision_score(y_test, knn_pred, average="weighted"))

print("Recall :", recall_score(y_test, knn_pred, average="weighted"))

print("F1 Score :", f1_score(y_test, knn_pred, average="weighted"))

print(confusion_matrix(y_test, knn_pred))

print(classification_report(y_test, knn_pred))

# ===================================================
# 2. Logistic Regression
# ===================================================

lr = LogisticRegression(max_iter=200)

lr.fit(X_train_scaled, y_train)

lr_pred = lr.predict(X_test_scaled)

print("========== Logistic Regression ==========")

print("Accuracy :", accuracy_score(y_test, lr_pred))

print("Precision :", precision_score(y_test, lr_pred, average="weighted"))

print("Recall :", recall_score(y_test, lr_pred, average="weighted"))

print("F1 Score :", f1_score(y_test, lr_pred, average="weighted"))

print(confusion_matrix(y_test, lr_pred))

print(classification_report(y_test, lr_pred))

# ===================================================
# 3. Naive Bayes
# ===================================================

nb = GaussianNB()

nb.fit(X_train, y_train)

nb_pred = nb.predict(X_test)

print("========== Naive Bayes ==========")

print("Accuracy :", accuracy_score(y_test, nb_pred))

print("Precision :", precision_score(y_test, nb_pred, average="weighted"))

print("Recall :", recall_score(y_test, nb_pred, average="weighted"))

print("F1 Score :", f1_score(y_test, nb_pred, average="weighted"))

print(confusion_matrix(y_test, nb_pred))

print(classification_report(y_test, nb_pred))

# ===================================================
# Comparison Table
# ===================================================

results = pd.DataFrame({

    "Model" : ["KNN","Logistic Regression","Naive Bayes"],

    "Accuracy" : [

        accuracy_score(y_test, knn_pred),

        accuracy_score(y_test, lr_pred),

        accuracy_score(y_test, nb_pred)

    ],

    "Precision" : [

        precision_score(y_test, knn_pred, average="weighted"),

        precision_score(y_test, lr_pred, average="weighted"),

        precision_score(y_test, nb_pred, average="weighted")

    ],

    "Recall" : [

        recall_score(y_test, knn_pred, average="weighted"),

        recall_score(y_test, lr_pred, average="weighted"),

        recall_score(y_test, nb_pred, average="weighted")

    ],

    "F1 Score" : [

        f1_score(y_test, knn_pred, average="weighted"),

        f1_score(y_test, lr_pred, average="weighted"),

        f1_score(y_test, nb_pred, average="weighted")

    ]

})

print("========== Model Comparison ==========")

print(results)

# ===================================================
# Best Model
# ===================================================

best_model = results.loc[results["Accuracy"].idxmax()]

print("\nBest Model")

print(best_model)