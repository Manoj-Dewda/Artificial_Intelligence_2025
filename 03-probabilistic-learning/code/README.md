# Naive Bayes — Implementation

Naive Bayes built from scratch with NumPy, covering both variants from the notes in this folder.

## Files

| File | Contents |
|---|---|
| [`naive_bayes.py`](naive_bayes.py) | `GaussianNB` (continuous features) and `MultinomialNB` (word counts, Laplace smoothing) |

## Running it

```bash
pip install -r ../../requirements.txt
python3 naive_bayes.py
```

## The idea in one line

Bayes' rule says `P(y|x) ∝ P(y) · P(x|y)`. The "naive" part is assuming features are conditionally independent given the class, which turns an intractable joint distribution into a simple product:

```
P(y|x₁...xₙ) ∝ P(y) · Π P(xᵢ|y)
```

The two variants differ only in how `P(xᵢ|y)` is modelled — a Gaussian per feature for continuous data, or smoothed relative word frequencies for counts.

## Sample output

```
Gaussian Naive Bayes — continuous features
Test accuracy: 1.000
  class 0: mean=[0.89 0.94]  var=[0.88 0.77]
  class 1: mean=[4.91 5.09]  var=[0.88 0.83]

Multinomial Naive Bayes — spam vs ham (bag of words)
Vocabulary size: 24

  SPAM  <- "free money now"
  ham   <- "meeting notes tomorrow"
  SPAM  <- "claim your prize"
  ham   <- "lecture at noon"
```

## Two implementation details that matter

**Log-probabilities.** Multiplying many small probabilities underflows to zero in floating point fast. Summing their logs instead is mathematically equivalent for comparison purposes (log is monotonic) and numerically stable — that's why every score in the code is a log-sum rather than a product.

**Laplace smoothing.** A word never seen with a given class would give `P(word|class) = 0`, and one zero wipes out the entire product. Adding `alpha` (here 1.0) to every count guarantees no probability is exactly zero. This is the same "add-one" trick from the notes.

## Things worth trying next

- Vary `alpha` and watch how it trades off between overfitting rare words and over-smoothing
- Compare `GaussianNB` against logistic regression on the same blobs — Naive Bayes converges with less data, logistic regression usually wins with more
- Swap the toy spam list for a real dataset (SMS Spam Collection, 20 Newsgroups) and add TF-IDF weighting
