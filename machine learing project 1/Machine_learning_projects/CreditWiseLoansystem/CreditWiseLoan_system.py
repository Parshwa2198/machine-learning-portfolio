import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from fontTools.ttLib.tables.S_I_N_G_ import table_S_I_N_G_
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("loan_approval_data.csv")


# ==========================================
# 2. BASIC DATA INSPECTION
# ==========================================

print("First 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical description:")
print(df.describe())


# ==========================================
# 3. REMOVE COMPLETELY EMPTY ROWS
# ==========================================

print("\nShape before removing completely empty rows:")
print(df.shape)

df = df.dropna(how="all")

print("\nShape after removing completely empty rows:")
print(df.shape)


# ==========================================
# 4. IDENTIFY CATEGORICAL COLUMNS
# ==========================================

categorical_cols = df.select_dtypes(include=["object"]).columns

print("\nCategorical columns:")
print(categorical_cols)


# ==========================================
# 5. IDENTIFY NUMERICAL COLUMNS
# ==========================================

numerical_cols = df.select_dtypes(include=["number"]).columns

print("\nNumerical columns:")
print(numerical_cols)


# ==========================================
# 6. COUNT COLUMNS
# ==========================================

print("\nNumber of categorical columns:", len(categorical_cols))
print("Number of numerical columns:", len(numerical_cols))
print("Total columns:", len(categorical_cols) + len(numerical_cols))


# ==========================================
# 7. HANDLE MISSING VALUES IN NUMERICAL DATA
# ==========================================

num_imp = SimpleImputer(
    missing_values=np.nan,
    strategy="mean"
)

df[numerical_cols] = num_imp.fit_transform(
    df[numerical_cols]
)


# ==========================================
# 8. HANDLE MISSING VALUES IN CATEGORICAL DATA
# ==========================================

cat_imp = SimpleImputer(
    missing_values=np.nan,
    strategy="most_frequent"
)

df[categorical_cols] = cat_imp.fit_transform(
    df[categorical_cols]
)


# ==========================================
# 9. CHECK MISSING VALUES AFTER IMPUTATION
# ==========================================

print("\nMissing values after imputation:")
print(df.isnull().sum())


# ==========================================
# 10. EXPLORATORY DATA ANALYSIS
#     LOAN APPROVAL DISTRIBUTION
# ==========================================

classes_count = df["Loan_Approved"].value_counts()

print("\nLoan approval distribution:")
print(classes_count)


# ==========================================
# 11. PIE CHART
# ==========================================

plt.figure(figsize=(6, 6))

plt.pie(
    classes_count,
    labels=classes_count.index,
    autopct="%1.1f%%"
)

plt.title("Is the Loan Approved or Not?")
plt.show()


# ==========================================
# 12. ANALYSIS OF CATEGORICAL COLUMNS
#     VALUE COUNTS IN ONE TABLE
# ==========================================

category_table = []

for col in categorical_cols:

    counts = df[col].value_counts()

    for category, count in counts.items():

        category_table.append({
            "Column": col,
            "Category": category,
            "Count": count
        })


category_table = pd.DataFrame(category_table)

print("\nCategorical Value Counts:")
print(category_table)

#analysis_income

# ==========================================
# 13. HISTOGRAM - APPLICANT INCOME
# ==========================================

analysis_income = sns.histplot(
    data=df,
    x="Applicant_Income",
    bins=20
)

plt.title("Distribution of Applicant Income")
plt.xlabel("Applicant Income")
plt.ylabel("Number of Applicants")

print("\nApplicant Income Statistics:")
print(df["Applicant_Income"].describe())

plt.show()
# ==========================================
# 14. HISTOGRAM - COAPPLICANT INCOME
# ==========================================

analysis_coapplicant_income = sns.histplot(
    data=df,
    x="Coapplicant_Income",
    bins=20
)

plt.title("Distribution of Coapplicant Income")
plt.xlabel("Coapplicant Income")
plt.ylabel("Number of Applicants")

plt.show()

# ==========================================
# OUTLIER BOXPLOT
# Applicant Income vs Loan Approval
# ==========================================

# ==========================================
# 14. BOX PLOTS
# Loan Approval vs Important Numerical Features
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Applicant Income
sns.boxplot(
    data=df,
    x="Loan_Approved",
    y="Applicant_Income",
    ax=axes[0, 0]
)
axes[0, 0].set_title("Applicant Income vs Loan Approval")
axes[0, 0].set_xlabel("Loan Approved")
axes[0, 0].set_ylabel("Applicant Income")


# 2. Credit Score
sns.boxplot(
    data=df,
    x="Loan_Approved",
    y="Credit_Score",
    ax=axes[0, 1]
)
axes[0, 1].set_title("Credit Score vs Loan Approval")
axes[0, 1].set_xlabel("Loan Approved")
axes[0, 1].set_ylabel("Credit Score")


# 3. DTI Ratio
sns.boxplot(
    data=df,
    x="Loan_Approved",
    y="DTI_Ratio",
    ax=axes[1, 0]
)
axes[1, 0].set_title("DTI Ratio vs Loan Approval")
axes[1, 0].set_xlabel("Loan Approved")
axes[1, 0].set_ylabel("DTI Ratio")


# 4. Savings
sns.boxplot(
    data=df,
    x="Loan_Approved",
    y="Savings",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Savings vs Loan Approval")
axes[1, 1].set_xlabel("Loan Approved")
axes[1, 1].set_ylabel("Savings")


# Adjust spacing
plt.tight_layout()

# Show all 4 plots
plt.show()

#credit score with load approved
sns.histplot(
    data=df,
    x="Credit_Score",
    hue="Loan_Approved",
    bins=20,
    multiple="dodge"
)

plt.title("Credit Score Distribution by Loan Approval")
plt.xlabel("Credit Score")
plt.ylabel("Number of Applicants")

plt.show()

df = df.dropna(subset=["Applicant_ID"])

from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# ==========================================
# LABEL ENCODING
# ==========================================

le = LabelEncoder()

df["Education_Level"] = le.fit_transform(df["Education_Level"])

df["Loan_Approved"] = le.fit_transform(df["Loan_Approved"])

print(df.head())


# ==========================================
# ONE-HOT ENCODING
# ==========================================

cols = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category"
]

ohe = OneHotEncoder(
    drop="first",
    sparse_output=False,
    handle_unknown="ignore"
)

encoded = ohe.fit_transform(df[cols])


# ==========================================
# CONVERT ENCODED DATA INTO DATAFRAME
# ==========================================

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(cols),
    index=df.index
)

print("\nEncoded categorical data:")
print(encoded_df.head())


# ==========================================
# COMBINE DATA
# ==========================================

df = pd.concat(
    [
        df.drop(columns=cols),
        encoded_df
    ],
    axis=1
)

print("\nFinal DataFrame:")
print(df.head())

print("\nFinal shape:")
print(df.shape)
df.describe()
print(df.describe())


# ==========================================
# CORRELATION HEATMAP
# ==========================================

num_cols = df.select_dtypes(include=["number"])

corr_matrix = num_cols.corr()

print("\nCorrelation Matrix:")
print(corr_matrix)


# Correlation with Loan_Approved
print("\nCorrelation with Loan_Approved:")
print(
    corr_matrix["Loan_Approved"]
    .sort_values(ascending=True)
)


# Heatmap
plt.figure(figsize=(15, 8))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()
# ==========================================
# TRAIN-TEST SPLIT + FEATURE SCALING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Separate features (X) and target (y)

X = df.drop("Loan_Approved", axis=1)

y = df["Loan_Approved"]

print("Target values:")
print(y.head())


# ==========================================
# TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTraining data:")
print(X_train.head())

print("\nTesting data:")
print(X_test.head())


print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


print("\nScaled training data:")
print(X_train_scaled[:5])

#Trainand evalute

# ==========================================
# LOGISTIC REGRESSION
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. CREATE LOGISTIC REGRESSION MODEL
# ==========================================

log_model = LogisticRegression(random_state=42)


# ==========================================
# 2. TRAIN THE MODEL
# ==========================================

log_model.fit(X_train_scaled, y_train)


# ==========================================
# 3. MAKE PREDICTIONS
# ==========================================

y_pred = log_model.predict(X_test_scaled)


# ==========================================
# 4. PRINT ACTUAL AND PREDICTED VALUES
# ==========================================

print("\nActual values:")
print(y_test.values)

print("\nPredicted values:")
print(y_pred)


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 6. ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

print("Accuracy (%):", accuracy * 100)


# ==========================================
# 7. PRECISION
# ==========================================

precision = precision_score(y_test, y_pred)

print("\nPrecision:")
print(precision)


# ==========================================
# 8. RECALL
# ==========================================

recall = recall_score(y_test, y_pred)

print("\nRecall:")
print(recall)


# ==========================================
# 9. F1 SCORE
# ==========================================

f1 = f1_score(y_test, y_pred)

print("\nF1 Score:")
print(f1)


# ==========================================
# KNN CLASSIFIER
# ==========================================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. CREATE KNN MODEL
# ==========================================

knn_model = KNeighborsClassifier(
    n_neighbors=5
)


# ==========================================
# 2. TRAIN THE MODEL
# ==========================================

knn_model.fit(X_train_scaled, y_train)


# ==========================================
# 3. MAKE PREDICTIONS
# ==========================================

y_pred_knn = knn_model.predict(X_test_scaled)


# ==========================================
# 4. ACTUAL VS PREDICTED VALUES
# ==========================================

print("\nActual values:")
print(y_test.values)

print("\nPredicted values:")
print(y_pred_knn)


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

cm_knn = confusion_matrix(y_test, y_pred_knn)

print("\nConfusion Matrix:")
print(cm_knn)


# ==========================================
# 6. ACCURACY
# ==========================================

accuracy_knn = accuracy_score(y_test, y_pred_knn)

print("\nAccuracy:")
print(accuracy_knn)

print("Accuracy (%):", accuracy_knn * 100)


# ==========================================
# 7. PRECISION
# ==========================================

precision_knn = precision_score(y_test, y_pred_knn)

print("\nPrecision:")
print(precision_knn)


# ==========================================
# 8. RECALL
# ==========================================

recall_knn = recall_score(y_test, y_pred_knn)

print("\nRecall:")
print(recall_knn)


# ==========================================
# 9. F1 SCORE
# ==========================================

f1_knn = f1_score(y_test, y_pred_knn)

print("\nF1 Score:")
print(f1_knn)

# ==========================================
# CONFUSION MATRIX - KNN
# ==========================================

cm_knn = confusion_matrix(y_test, y_pred_knn)

print("\nKNN Confusion Matrix:")
print(cm_knn)

# ==========================================
# NAIVE BAYES CLASSIFIER
# ==========================================

from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. CREATE NAIVE BAYES MODEL
# ==========================================

nb_model = GaussianNB()


# ==========================================
# 2. TRAIN THE MODEL
# ==========================================

nb_model.fit(X_train_scaled, y_train)


# ==========================================
# 3. MAKE PREDICTIONS
# ==========================================

y_pred_nb = nb_model.predict(X_test_scaled)


# ==========================================
# 4. ACTUAL VS PREDICTED VALUES
# ==========================================

print("\nActual values:")
print(y_test.values)

print("\nPredicted values:")
print(y_pred_nb)


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

cm_nb = confusion_matrix(y_test, y_pred_nb)

print("\nNaive Bayes Confusion Matrix:")
print(cm_nb)


# ==========================================
# 6. TN, FP, FN, TP
# ==========================================

TN, FP, FN, TP = cm_nb.ravel()

print("\nTrue Negative (TN):", TN)
print("False Positive (FP):", FP)
print("False Negative (FN):", FN)
print("True Positive (TP):", TP)


# ==========================================
# 7. ACCURACY
# ==========================================

accuracy_nb = accuracy_score(y_test, y_pred_nb)

print("\nAccuracy:")
print(accuracy_nb)

print("Accuracy (%):", accuracy_nb * 100)


# ==========================================
# 8. PRECISION
# ==========================================

precision_nb = precision_score(y_test, y_pred_nb)

print("\nPrecision:")
print(precision_nb)


# ==========================================
# 9. RECALL
# ==========================================

recall_nb = recall_score(y_test, y_pred_nb)

print("\nRecall:")
print(recall_nb)


# ==========================================
# 10. F1 SCORE
# ==========================================

f1_nb = f1_score(y_test, y_pred_nb)

print("\nF1 Score:")
print(f1_nb)


#comparison of all models
# ==========================================
# TRAIN AND EVALUATE MODELS
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import pandas as pd


# ==========================================
# 1. CREATE MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Naive Bayes": GaussianNB()
}


# ==========================================
# 2. TRAIN AND EVALUATE ALL MODELS
# ==========================================

results = []


for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    # -----------------------------
    # Train model
    # -----------------------------

    model.fit(
        X_train_scaled,
        y_train
    )

    # -----------------------------
    # Prediction
    # -----------------------------

    y_pred = model.predict(
        X_test_scaled
    )

    # -----------------------------
    # Confusion Matrix
    # -----------------------------

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    print("\nConfusion Matrix:")
    print(cm)

    # -----------------------------
    # Extract TN, FP, FN, TP
    # -----------------------------

    TN, FP, FN, TP = cm.ravel()

    print("\nTrue Negative (TN):", TN)
    print("False Positive (FP):", FP)
    print("False Negative (FN):", FN)
    print("True Positive (TP):", TP)

    # -----------------------------
    # Evaluation metrics
    # -----------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # -----------------------------
    # Print metrics
    # -----------------------------

    print("\nAccuracy:", accuracy)
    print("Accuracy (%):", accuracy * 100)

    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    # -----------------------------
    # Save results
    # -----------------------------

    results.append({

        "Model": model_name,

        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP,

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# ==========================================
# 3. CREATE MODEL COMPARISON TABLE
# ==========================================

results_df = pd.DataFrame(results)

print("\n\n" + "=" * 90)
print("MODEL COMPARISON")
print("=" * 90)

print(results_df.to_string(index=False))


# ==========================================
# 4. SORT MODELS
# ==========================================

print("\n\nModels sorted by F1 Score:")

print(
    results_df
    .sort_values(
        by="F1 Score",
        ascending=False
    )
    .to_string(index=False)
)


# ==========================================
# 5. FIND MODEL WITH LOWEST FP
# ==========================================

best_fp_model = results_df.loc[
    results_df["FP"].idxmin()
]

print("\n\nModel with lowest False Positives:")
print(best_fp_model)


# ==========================================
# 6. FIND MODEL WITH LOWEST FN
# ==========================================

best_fn_model = results_df.loc[
    results_df["FN"].idxmin()
]

print("\n\nModel with lowest False Negatives:")
print(best_fn_model)


#Feature engineering
# ============================================================
# FEATURE ENGINEERING + TRAIN/TEST SPLIT + MODEL COMPARISON
# ============================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 1. FEATURE ENGINEERING
# ============================================================

# Create squared features
df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2

print("\nFeature Engineering:")
print(
    df[
        [
            "DTI_Ratio",
            "DTI_Ratio_sq",
            "Credit_Score",
            "Credit_Score_sq"
        ]
    ].head()
)


# ============================================================
# 2. DEFINE FEATURES (X) AND TARGET (y)
# ============================================================

# Applicant_ID is only an identifier,
# so we do not use it as a model feature.

X = df.drop(
    columns=[
        "Applicant_ID",
        "Loan_Approved"
    ]
)

y = df["Loan_Approved"]


print("\nNumber of features:", X.shape[1])
print("Number of samples:", X.shape[0])


# ============================================================
# 3. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ============================================================
# 4. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

# Fit ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaling to test data
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed.")


# ============================================================
# 5. CREATE MODELS
# ============================================================

models = {

    "Logistic Regression":
        LogisticRegression(random_state=42),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "KNN":
        KNeighborsClassifier(n_neighbors=5),

    "Naive Bayes":
        GaussianNB()
}


# ============================================================
# 6. TRAIN AND EVALUATE ALL MODELS
# ============================================================

results = []


for model_name, model in models.items():

    print("\n")
    print("=" * 70)
    print(model_name)
    print("=" * 70)


    # --------------------------------------------------------
    # TRAIN + PREDICT
    # --------------------------------------------------------

    # Decision Tree does not require feature scaling
    if model_name == "Decision Tree":

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

    else:

        # Logistic Regression, KNN and Naive Bayes
        # use scaled features

        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    print("\nConfusion Matrix:")
    print(cm)


    # --------------------------------------------------------
    # TN, FP, FN, TP
    # --------------------------------------------------------

    TN, FP, FN, TP = cm.ravel()

    print("\nTrue Negative (TN):", TN)
    print("False Positive (FP):", FP)
    print("False Negative (FN):", FN)
    print("True Positive (TP):", TP)


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # PRINT METRICS
    # --------------------------------------------------------

    print("\nAccuracy:", round(accuracy, 4))
    print("Accuracy (%):", round(accuracy * 100, 2), "%")

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results.append({

        "Model": model_name,

        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP,

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,

        # Important for our CreditWise business goal
        "FP + FN": FP + FN
    })


# ============================================================
# 7. FINAL MODEL COMPARISON TABLE
# ============================================================

results_df = pd.DataFrame(results)


print("\n\n")
print("=" * 110)
print("FINAL MODEL COMPARISON")
print("=" * 110)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format
        }
    )
)


# ============================================================
# 8. SORT MODELS BY BUSINESS ERRORS
# ============================================================

comparison_sorted = results_df.sort_values(
    by=["FP + FN", "F1 Score"],
    ascending=[True, False]
)

print("\n\n")
print("=" * 110)
print("MODELS SORTED BY CREDITWISE CRITERIA")
print("=" * 110)

print(
    comparison_sorted.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format
        }
    )
)


# ============================================================
# 9. BEST MODEL
# ============================================================

best_model = comparison_sorted.iloc[0]


print("\n\n")
print("=" * 70)
print("BEST MODEL FOR CREDITWISE")
print("=" * 70)

print("\nBest Model:", best_model["Model"])

print("TN:", best_model["TN"])
print("FP:", best_model["FP"])
print("FN:", best_model["FN"])
print("TP:", best_model["TP"])

print("Accuracy:", round(best_model["Accuracy"], 4))
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1 Score:", round(best_model["F1 Score"], 4))

print("Total FP + FN:", best_model["FP + FN"])


# ============================================================
# 10. LOWEST FP AND LOWEST FN
# ============================================================

lowest_fp = results_df.loc[
    results_df["FP"].idxmin()
]

lowest_fn = results_df.loc[
    results_df["FN"].idxmin()
]


print("\n")
print("Model with LOWEST FP:")
print(lowest_fp["Model"], "-> FP =", lowest_fp["FP"])

print("\nModel with LOWEST FN:")
print(lowest_fn["Model"], "-> FN =", lowest_fn["FN"])
