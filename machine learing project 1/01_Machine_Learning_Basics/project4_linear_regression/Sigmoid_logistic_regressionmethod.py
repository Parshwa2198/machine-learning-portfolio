import numpy as np


# =====================================================
# Logistic Regression with Gradient Descent
# =====================================================

class LogisticRegression:

    # -------------------------------------------------
    # Constructor
    # -------------------------------------------------
    def __init__(self, learning_rate=0.1, n_iter=1000):

        # Bias = θ0
        self.bias = None

        # Weights = θ1, θ2, ...
        self.weights = None

        # Learning rate = α
        self.lr = learning_rate

        # Number of iterations
        self.n_iter = n_iter


    # -------------------------------------------------
    # Sigmoid Function
    # -------------------------------------------------
    def _sigmoid(self, z):

        return 1 / (1 + np.exp(-z))


    # -------------------------------------------------
    # Training
    # -------------------------------------------------
    def fit(self, X, y):

        # Number of samples and features
        m, n = X.shape

        # Initialize bias and weights
        self.bias = 0
        self.weights = np.zeros(n)


        # -------------------------------------------------
        # Gradient Descent
        # -------------------------------------------------
        for i in range(self.n_iter):

            # Step 1: Calculate z
            z = self.bias + np.dot(X, self.weights)

            # Step 2: Calculate probability
            y_pred = self._sigmoid(z)


            # Step 3: Calculate gradients

            # Bias gradient
            db = (1 / m) * np.sum(y_pred - y)

            # Weight gradient
            dw = (1 / m) * np.dot(X.T, (y_pred - y))


            # Step 4: Update bias
            self.bias -= self.lr * db

            # Step 5: Update weights
            self.weights -= self.lr * dw


    # -------------------------------------------------
    # Get Probabilities
    # -------------------------------------------------
    def get_probabilities(self, X):

        # Calculate z
        z = self.bias + np.dot(X, self.weights)

        # Convert z into probability
        return self._sigmoid(z)


    # -------------------------------------------------
    # Prediction
    # -------------------------------------------------
    def predict(self, X, threshold=0.5):

        # Get probabilities
        probabilities = self.get_probabilities(X)

        # Convert probability into 0 or 1
        y_pred_bool = probabilities >= threshold

        # Convert True/False into 1/0
        return y_pred_bool.astype(int)


# =====================================================
# DATA
# =====================================================

X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5]
])

y = np.array([
    0,
    0,
    1,
    1
])


# =====================================================
# CREATE MODEL
# =====================================================

model = LogisticRegression(
    learning_rate=0.1,
    n_iter=1000
)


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

print("\nProbabilities:")
print(model.get_probabilities(X))

print("\nBias:")
print(model.bias)

print("\nWeights:")
print(model.weights)