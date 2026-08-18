"""
K-Means Clustering from Scratch
-------------------------------
Lloyd's algorithm with k-means++ initialization, NumPy only.
Also demonstrates the elbow method for choosing k.

Run:
    python kmeans.py
"""

import numpy as np


class KMeans:
    def __init__(self, k=3, max_iters=300, tol=1e-4, seed=0):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.rng = np.random.default_rng(seed)
        self.centroids = None
        self.labels = None
        self.inertia_ = None

    def _init_centroids(self, X):
        """k-means++ : spread initial centroids out to avoid poor local minima."""
        centroids = [X[self.rng.integers(len(X))]]
        for _ in range(self.k - 1):
            dists = np.min(
                [np.sum((X - c) ** 2, axis=1) for c in centroids], axis=0
            )
            total = dists.sum()
            probs = dists / total if total > 0 else np.full(len(X), 1 / len(X))
            centroids.append(X[self.rng.choice(len(X), p=probs)])
        return np.array(centroids)

    def fit(self, X):
        self.centroids = self._init_centroids(X)

        for _ in range(self.max_iters):
            # Assign each point to the nearest centroid
            distances = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
            self.labels = np.argmin(distances, axis=1)

            # Recompute centroids
            new_centroids = np.array([
                X[self.labels == i].mean(axis=0) if np.any(self.labels == i)
                else X[self.rng.integers(len(X))]        # re-seed an empty cluster
                for i in range(self.k)
            ])

            shift = np.linalg.norm(new_centroids - self.centroids)
            self.centroids = new_centroids
            if shift < self.tol:
                break

        # Inertia = within-cluster sum of squared distances
        self.inertia_ = sum(
            np.sum((X[self.labels == i] - self.centroids[i]) ** 2)
            for i in range(self.k)
        )
        return self

    def predict(self, X):
        distances = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
        return np.argmin(distances, axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Three well-separated blobs
    true_centers = np.array([[0, 0], [6, 6], [-6, 5]])
    X = np.vstack([rng.normal(c, 1.0, size=(80, 2)) for c in true_centers])

    model = KMeans(k=3, seed=1).fit(X)

    print("True centers (sorted):")
    print(np.round(true_centers[np.lexsort(true_centers.T[::-1])], 2))
    print("\nFound centroids (sorted):")
    found = model.centroids
    print(np.round(found[np.lexsort(found.T[::-1])], 2))
    print(f"\nInertia: {model.inertia_:.2f}")
    print(f"Cluster sizes: {np.bincount(model.labels)}")

    print("\nElbow method — inertia for k = 1..6:")
    for k in range(1, 7):
        inertia = KMeans(k=k, seed=1).fit(X).inertia_
        bar = "#" * int(inertia / 200)
        print(f"  k={k}: {inertia:9.1f}  {bar}")
    print("\n(Look for the 'elbow' where inertia stops dropping sharply — here, k=3.)")
