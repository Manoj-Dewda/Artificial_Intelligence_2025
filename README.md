# Artificial Intelligence 2025

Notes and code from the AI course at Sitare University. Lecture slides organized by topic, plus my own implementations of the main algorithms.

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

## About

I'm keeping this repo as I go through the course. The PDFs are the lecture material, grouped by topic. The `code/` folders are mine — I wrote each algorithm from scratch to make sure I actually understood it, rather than just reading the slides.

Anyone is welcome to use any of it.

## Contents

**Foundations**

| Topic | Notes |
|---|---|
| Foundations & History of AI | [notes](01-foundations/foundations-and-history-of-ai.pdf) |

**Search Algorithms**

| Topic | Notes | Code |
|---|---|---|
| Uninformed Search | [notes](02-search-algorithms/uninformed-search.pdf) | |
| Breadth-First Search | [notes](02-search-algorithms/search-bfs.pdf) | [bfs.py](02-search-algorithms/code/bfs.py) |
| Depth-First Search | [notes](02-search-algorithms/search-dfs.pdf) | |
| Greedy Best-First Search | [notes](02-search-algorithms/search-greedy-bfs.pdf) | |
| A* Search | [notes](02-search-algorithms/search-a-star.pdf) | [a_star.py](02-search-algorithms/code/a_star.py) |
| Adversarial Search | [notes](02-search-algorithms/adversarial-search.pdf) | [minimax.py](02-search-algorithms/code/minimax.py) |
| Constraint Satisfaction | [notes](02-search-algorithms/csp.pdf) | |

**Probabilistic Learning**

| Topic | Notes | Code |
|---|---|---|
| MLE vs MAP | [notes](03-probabilistic-learning/mle-vs-map.pdf) | |
| Naïve Bayes | [notes](03-probabilistic-learning/naive-bayes.pdf) | [naive_bayes.py](03-probabilistic-learning/code/naive_bayes.py) |

**Machine Learning**

| Topic | Notes | Code |
|---|---|---|
| Linear Regression | [notes](04-machine-learning/linear-regression.pdf) | [linear_regression.py](04-machine-learning/code/linear_regression.py) |
| Logistic Regression | [notes](04-machine-learning/logistic-regression.pdf) | [logistic_regression.py](04-machine-learning/code/logistic_regression.py) |
| K-Means Clustering | [notes](04-machine-learning/k-means-clustering.pdf) | [kmeans.py](04-machine-learning/code/kmeans.py) |

**Deep Learning & NLP**

| Topic | Notes |
|---|---|
| Transformers & BERT | [notes](05-deep-learning-nlp/transformers-bert.pdf) |

**Assignments**

| | |
|---|---|
| Assignment 1 | [PDF](assignments/assignment-1.pdf) |

## Running the code

Everything is written in plain Python with NumPy. No scikit-learn — the whole point was to write the update rules myself.

```bash
git clone https://github.com/Manoj-Dewda/Artificial_Intelligence_2025.git
cd Artificial_Intelligence_2025
pip install -r requirements.txt

python3 02-search-algorithms/code/a_star.py
python3 04-machine-learning/code/linear_regression.py
```

Each script runs on its own and prints a demo. The search algorithms need no dependencies at all.

Where I could, I made the code check itself: linear regression compares its gradient descent result against the closed-form normal equation, minimax self-plays tic-tac-toe to a draw (which is the correct result under perfect play), and k-means is run on data with known cluster centers.

Each `code/` folder has its own README with sample output and notes on complexity.

## Still to do

- [ ] CSP solver with backtracking
- [ ] Neural network from scratch (forward pass + backprop)
- [ ] Reinforcement learning notes
- [ ] Capstone project

## Credits

The lecture PDFs are course material from the Sitare University AI course — credit for those goes to the instructor. The code and the organization are mine.

## License

[CC BY 4.0](LICENSE). Use anything here however you like.

## Contributing

If you spot a mistake in my code or notes, open an issue or a pull request. Happy to be corrected.

— Manoj Dewda
