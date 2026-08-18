"""
Logistic Regression from Scratch
--------------------------------
Binary classifier trained with gradient descent on binary cross-entropy loss.
NumPy only — no scikit-learn.

Run:
    python logistic_regression.py
"""

import numpy as np


def sigmoid(z):
    # Clipped to avoid overflow warnings on large |z|
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


class LogisticRegression:
    def __init__(self, lr=0.1, n_iters=3000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.losses = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            z = X @ self.weights + self.bias
            probs = sigmoid(z)

            # Binary cross-entropy (eps keeps log finite)
            eps = 1e-12
            loss = -np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))
            self.losses.append(loss)

            error = probs - y
            dw = (1 / n_samples) * (X.T @ error)
            db = (1 / n_samples) * np.sum(error)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def confusion_matrix(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp, tn, fp, fn


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Two Gaussian blobs, one per class
    class0 = rng.normal(loc=[-2, -2], scale=1.2, size=(150, 2))
    class1 = rng.normal(loc=[2, 2], scale=1.2, size=(150, 2))
    X = np.vstack([class0, class1])
    y = np.hstack([np.zeros(150), np.ones(150)])

    # Shuffle, then split 80/20
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = LogisticRegression(lr=0.1, n_iters=3000).fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = np.mean(y_pred == y_test)
    tp, tn, fp, fn = confusion_matrix(y_test, y_pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"Learned weights: {np.round(model.weights, 3)}  bias: {round(model.bias, 3)}")
    print(f"Final loss:      {model.losses[-1]:.4f}\n")
    print(f"Test accuracy:   {accuracy:.3f}")
    print(f"Precision:       {precision:.3f}")
    print(f"Recall:          {recall:.3f}")
    print(f"F1 score:        {f1:.3f}")
    print(f"\nConfusion matrix -> TP:{tp}  TN:{tn}  FP:{fp}  FN:{fn}")
