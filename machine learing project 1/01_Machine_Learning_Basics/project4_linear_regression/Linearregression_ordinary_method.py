import numpy as np


# =====================================================
# Linear Regression with OLS
# =====================================================

class LinearRegressionOLS:

    # -------------------------------------------------
    # Constructor
    # -------------------------------------------------
    def __init__(self):

        # We don't know bias and weights yet
        self.bias = None
        self.weights = None

    # -------------------------------------------------
    # Training
    # -------------------------------------------------
    def fit(self, X, y):

        # Number of samples and features
        m, n = X.shape

        # Add a column of 1s for the bias
        X_b = np.c_[np.ones((m, 1)), X]

        # -------------------------------------------------
        # Normal Equation
        #
        # θ = (Xᵀ X)⁻¹ Xᵀ y
        # -------------------------------------------------

        theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

        # First value = bias
        self.bias = theta[0]

        # Remaining values = weights
        self.weights = theta[1:]

    # -------------------------------------------------
    # Prediction
    # -------------------------------------------------
    def predict(self, X):

        # y = bias + X × weights
        y_pred = self.bias + np.dot(X, self.weights)

        return y_pred


# =====================================================
# DATA
# =====================================================

X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
])

y = np.array([
    2,
    4,
    6,
    8,
    10
])


# =====================================================
# CREATE MODEL
# =====================================================

model = LinearRegressionOLS()


# =====================================================
# TRAIN MODEL
# =====================================================

model.fit(X, y)


# =====================================================
# PREDICTION
# =====================================================

y_pred = model.predict(X)


# =====================================================
# RESULTS
# =====================================================

print("Predictions:")
print(y_pred)

print("\nBias:")
print(model.bias)

print("\nWeights:")
print(model.weights)