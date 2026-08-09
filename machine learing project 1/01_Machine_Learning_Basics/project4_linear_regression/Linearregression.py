import numpy as np


class LinearRegression:

    def __init__(self, learning_rate=0.01, n_iterations=1000000000000000000000000000000000000000000000000000000):
        self.bias = 0
        self.weights = None
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

    def fit(self, X, y):

        # Number of samples and features
        m, n = X.shape

        # Initialize parameters
        self.weights = np.zeros(n)
        self.bias = 0

        # Gradient Descent
        for i in range(self.n_iterations):

            # Prediction
            y_pred = np.dot(X, self.weights) + self.bias

            # Gradients
            dw = (1 / m) * np.dot(X.T, (y_pred - y))
            db = (1 / m) * np.sum(y_pred - y)

            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


# ------------------------
# Example
# ------------------------
X = np.array([[1],
              [2],
              [3],
              [4],
              [5]])

y = np.array([2, 4, 6, 8, 10])

model = LinearRegression(learning_rate=0.01, n_iterations=1000)
model.fit(X, y)

y_pred = model.predict(X)

print("Predictions:")
print(y_pred)

print("Weights:", model.weights)
print("Bias:", model.bias)