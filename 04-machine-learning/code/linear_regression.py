"""
Linear Regression from Scratch
------------------------------
Gradient descent on mean squared error, implemented with NumPy only.
Compared against the closed-form normal equation as a correctness check.

Run:
    python linear_regression.py
"""

import numpy as np


class LinearRegression:
    def __init__(self, lr=0.01, n_iters=2000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y

            # Gradients of MSE
            dw = (2 / n_samples) * (X.T @ error)
            db = (2 / n_samples) * np.sum(error)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            self.history.append(np.mean(error ** 2))

        return self

    def predict(self, X):
        return X @ self.weights + self.bias


def normal_equation(X, y):
    """Closed-form solution: w = (X'X)^-1 X'y, with a bias column added."""
    X_b = np.c_[np.ones(len(X)), X]
    theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
    return theta[0], theta[1:]


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Synthetic data: y = 3*x1 - 2*x2 + 5 + noise
    X = rng.uniform(-5, 5, size=(200, 2))
    true_w = np.array([3.0, -2.0])
    true_b = 5.0
    y = X @ true_w + true_b + rng.normal(0, 1.0, size=200)

    model = LinearRegression(lr=0.02, n_iters=3000).fit(X, y)
    preds = model.predict(X)

    print("True coefficients:      ", true_w, "bias:", true_b)
    print("Gradient descent found: ", np.round(model.weights, 3),
          "bias:", round(model.bias, 3))

    cf_b, cf_w = normal_equation(X, y)
    print("Normal equation found:  ", np.round(cf_w, 3), "bias:", round(cf_b, 3))

    print(f"\nFinal MSE: {model.history[-1]:.4f}")
    print(f"R^2 score: {r2_score(y, preds):.4f}")
