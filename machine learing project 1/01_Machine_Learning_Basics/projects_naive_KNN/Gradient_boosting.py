

# ==========================================
# IMPORT LIBRARIES
# ==========================================

from sklearn.ensemble import (
    GradientBoostingRegressor,
    GradientBoostingClassifier
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
from sklearn.datasets import make_regression, make_classification


# ==========================================
# PART 1: GRADIENT BOOSTING REGRESSION
# ==========================================

# Create synthetic regression dataset
X, y = make_regression(
    n_samples=1000,
    n_features=100,
    noise=20,
    bias=1,
    n_targets=1,
    random_state=42
)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create regression model
gbr = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    random_state=42
)

# Train the model
gbr.fit(X_train, y_train)

# Predict test data
y_pred = gbr.predict(X_test)

# Calculate R2 score
print("REGRESSION RESULTS")
print("R2 Score:", r2_score(y_test, y_pred))


# ==========================================
# PART 2: GRADIENT BOOSTING CLASSIFICATION
# ==========================================

# Create synthetic classification dataset
X, y = make_classification(
    n_samples=1000,
    n_features=100,
    n_informative=2,
    random_state=42
)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# Create classification model
gbc = GradientBoostingClassifier(
    learning_rate=0.1,
    n_estimators=150,
    max_depth=3,
    random_state=42
)

# Train the model
gbc.fit(X_train, y_train)

# Predict test data
y_pred = gbc.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nCLASSIFICATION RESULTS")
print("Accuracy Score:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")
