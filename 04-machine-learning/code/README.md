# Machine Learning — Implementations

Core ML algorithms written from scratch with NumPy, matching the notes in this folder. No scikit-learn — the point is that every gradient and update rule is visible.

## Files

| File | Algorithm | Trained by |
|---|---|---|
| [`linear_regression.py`](linear_regression.py) | Linear Regression | Gradient descent on MSE, verified against the closed-form normal equation |
| [`logistic_regression.py`](logistic_regression.py) | Logistic Regression | Gradient descent on binary cross-entropy |
| [`kmeans.py`](kmeans.py) | K-Means Clustering | Lloyd's algorithm with k-means++ initialization |

## Running them

```bash
pip install -r ../../requirements.txt
python3 linear_regression.py
python3 logistic_regression.py
python3 kmeans.py
```

## Sample output

**`linear_regression.py`** — data generated from `y = 3x₁ - 2x₂ + 5 + noise`. Gradient descent lands on the same answer as the closed-form solution, which is the correctness check:

```
True coefficients:       [ 3. -2.] bias: 5.0
Gradient descent found:  [ 3.037 -2.051] bias: 4.959
Normal equation found:   [ 3.037 -2.051] bias: 4.959

Final MSE: 0.9589
R^2 score: 0.9909
```

**`logistic_regression.py`** — evaluated on a held-out 20% test split, with a full confusion matrix rather than accuracy alone:

```
Test accuracy:   0.983
Precision:       0.969
Recall:          1.000
F1 score:        0.984

Confusion matrix -> TP:31  TN:28  FP:1  FN:0
```

**`kmeans.py`** — recovers the three true cluster centers, then runs the elbow method:

```
True centers:      [[-6  5]  [ 0  0]  [ 6  6]]
Found centroids:   [[-6.01  5.02]  [-0.05 -0.07]  [ 6.11  5.93]]

Elbow method — inertia for k = 1..6:
  k=1:    7993.6  #######################################
  k=2:    2896.0  ##############
  k=3:     441.2  ##
  k=4:     379.9  #
  k=5:     321.1  #
  k=6:     288.0  #
```

The sharp drop up to k=3 and the flat tail after it is the elbow — exactly where the true number of clusters sits.

## Implementation details worth knowing

**Why the normal equation is included.** `w = (XᵀX)⁻¹Xᵀy` solves linear regression exactly in one step, so it makes a perfect unit test for the iterative version — if gradient descent has a bug in its derivative, the two answers diverge. (In practice the closed form is only usable when the feature count is small; it's O(n³) in the number of features.)

**Sigmoid clipping.** `exp(-z)` overflows for large negative `z`, so `z` is clipped to ±500 before exponentiating. Standard defensive practice, not a hack.

**k-means++ initialization.** Picking initial centroids uniformly at random often converges to a bad local minimum. k-means++ picks each next centroid with probability proportional to its squared distance from the closest existing one, which spreads them out and dramatically improves the odds of a good solution.

**Empty-cluster handling.** If a centroid ends up owning no points, its mean is undefined (`nan`). The code re-seeds it to a random data point instead — a small detail most textbook pseudocode omits.

## Things worth trying next

- Add L2 regularization (ridge) to linear regression and watch the coefficients shrink
- Plot the loss curves — both models store their history in `self.history` / `self.losses`
- Implement mini-batch gradient descent and compare its convergence against full-batch
- Add silhouette score to k-means as a second way to choose k, and see whether it agrees with the elbow
