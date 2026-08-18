"""
Naive Bayes from Scratch
------------------------
Two variants:
  1. GaussianNB      — continuous features, assumes each is normally distributed
  2. MultinomialNB   — word counts, with Laplace smoothing (text classification)

Both use log-probabilities to avoid floating-point underflow.

Run:
    python naive_bayes.py
"""

import numpy as np


class GaussianNB:
    """P(x|y) modelled as a Gaussian per feature per class."""

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mean = {}
        self.var = {}
        self.log_prior = {}

        for c in self.classes:
            X_c = X[y == c]
            self.mean[c] = X_c.mean(axis=0)
            self.var[c] = X_c.var(axis=0) + 1e-9   # epsilon avoids divide-by-zero
            self.log_prior[c] = np.log(len(X_c) / len(X))
        return self

    def _log_likelihood(self, X, c):
        mean, var = self.mean[c], self.var[c]
        return np.sum(
            -0.5 * np.log(2 * np.pi * var) - ((X - mean) ** 2) / (2 * var),
            axis=1,
        )

    def predict(self, X):
        posteriors = np.column_stack([
            self.log_prior[c] + self._log_likelihood(X, c) for c in self.classes
        ])
        return self.classes[np.argmax(posteriors, axis=1)]


class MultinomialNB:
    """Word-count Naive Bayes with Laplace (add-alpha) smoothing."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_features = X.shape[1]
        self.log_prior = {}
        self.log_prob = {}

        for c in self.classes:
            X_c = X[y == c]
            self.log_prior[c] = np.log(len(X_c) / len(X))
            counts = X_c.sum(axis=0) + self.alpha
            self.log_prob[c] = np.log(counts / counts.sum())
        return self

    def predict(self, X):
        posteriors = np.column_stack([
            self.log_prior[c] + X @ self.log_prob[c] for c in self.classes
        ])
        return self.classes[np.argmax(posteriors, axis=1)]


# ----------------------------------------------------------------------------

def demo_gaussian():
    print("=" * 60)
    print("Gaussian Naive Bayes — continuous features")
    print("=" * 60)

    rng = np.random.default_rng(1)
    X = np.vstack([
        rng.normal([1, 1], 1.0, size=(120, 2)),
        rng.normal([5, 5], 1.0, size=(120, 2)),
    ])
    y = np.hstack([np.zeros(120, dtype=int), np.ones(120, dtype=int)])

    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    split = int(0.8 * len(X))

    model = GaussianNB().fit(X[:split], y[:split])
    preds = model.predict(X[split:])
    print(f"Test accuracy: {np.mean(preds == y[split:]):.3f}")
    for c in model.classes:
        print(f"  class {c}: mean={np.round(model.mean[c], 2)}  "
              f"var={np.round(model.var[c], 2)}")


def demo_multinomial():
    print()
    print("=" * 60)
    print("Multinomial Naive Bayes — spam vs ham (bag of words)")
    print("=" * 60)

    docs = [
        ("win free money now", 1),
        ("free prize claim now", 1),
        ("cheap loans win big", 1),
        ("claim your free cash prize", 1),
        ("meeting tomorrow at noon", 0),
        ("lecture notes attached", 0),
        ("can we reschedule the meeting", 0),
        ("assignment deadline tomorrow", 0),
    ]

    # Build vocabulary and count matrix
    vocab = sorted({w for text, _ in docs for w in text.split()})
    index = {w: i for i, w in enumerate(vocab)}

    X = np.zeros((len(docs), len(vocab)))
    y = np.array([label for _, label in docs])
    for row, (text, _) in enumerate(docs):
        for word in text.split():
            X[row, index[word]] += 1

    model = MultinomialNB(alpha=1.0).fit(X, y)

    tests = [
        "free money now",
        "meeting notes tomorrow",
        "claim your prize",
        "lecture at noon",
    ]
    labels = {0: "ham ", 1: "SPAM"}

    print(f"Vocabulary size: {len(vocab)}\n")
    for text in tests:
        vec = np.zeros((1, len(vocab)))
        for word in text.split():
            if word in index:          # unseen words are simply ignored
                vec[0, index[word]] += 1
        pred = model.predict(vec)[0]
        print(f"  {labels[pred]}  <- \"{text}\"")


if __name__ == "__main__":
    demo_gaussian()
    demo_multinomial()
