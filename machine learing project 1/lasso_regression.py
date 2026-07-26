import pandas as pd
import numpy as np
from charset_normalizer.cd import alpha_unicode_split

# Import Linear Models
from sklearn.linear_model import Lasso, LassoCV

# Import train-test split
from sklearn.model_selection import train_test_split

# Import evaluation metrics
from sklearn.metrics import mean_squared_error, r2_score

# =====================================================
# READ THE DATASET
# =====================================================

insurance_data = pd.read_csv("insurance.csv")

print("First 5 Rows of Dataset")
print(insurance_data.head())

# =====================================================
# DATA PREPROCESSING
# =====================================================

# Independent Variables (Features)
X = insurance_data.drop(columns=["charges"])

# Dependent Variable (Target)
Y = insurance_data["charges"]

# Convert the 'region' column into dummy variables
# drop_first=True removes one dummy column to avoid the Dummy Variable Trap
X = pd.get_dummies(
    X,
    columns=["region"],
    drop_first=True,
    dtype=int
)

# Convert categorical values into numbers
X["sex"] = X["sex"].map({"female": 1, "male": 0})
X["smoker"] = X["smoker"].map({"yes": 1, "no": 0})

print("\nProcessed Dataset")
print(X.head())

# =====================================================
# SPLIT THE DATASET
# =====================================================

# 80% Training Data
# 20% Testing Data
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# LASSO REGRESSION
# =====================================================

# Different alpha values
# Alpha controls the amount of penalty
alphas = [0.001, 0.01, 0.1, 1, 2, 5, 10, 100]

# Empty list to store Mean Squared Error
mses = []

print("\n====================================")
print("LASSO REGRESSION RESULTS")
print("====================================")

# Train one model for each alpha value
for a in alphas:

    print("\nAlpha =", a)

    # Create Lasso Regression Model
    model = Lasso(alpha=a, max_iter=10000)

    # Train the model
    model.fit(X_train, Y_train)

    # Predict Test Data
    Y_pred = model.predict(X_test)

    # Calculate Mean Squared Error
    mse = mean_squared_error(Y_test, Y_pred)

    # Calculate R² Score
    r2 = r2_score(Y_test, Y_pred)

    # Store MSE
    mses.append(mse)

    # Display Results
    print("Mean Squared Error :", round(mse, 2))
    print("R² Score           :", round(r2, 4))

# =====================================================
# BEST ALPHA
# =====================================================

best_index = np.argmin(mses)

print("\n====================================")
print("BEST MODEL")
print("====================================")

print("Best Alpha :", alphas[best_index])
print("Lowest MSE :", round(mses[best_index], 2))

from sklearn.linear_model import LassoCV
alphas = [0.001, 0.01, 0.1, 1, 2, 5, 10, 100]
lasso_cv_model=LassoCV(alphas=alphas,
                       cv=5,
                       max_iter=1000,
                       random_state=42)
lasso_cv_model.fit(X_train, Y_train)
print("best alpha:", lasso_cv_model.alpha_)
