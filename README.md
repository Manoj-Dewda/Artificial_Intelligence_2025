# 🧠 Artificial Intelligence 2025

**A structured, living knowledge base from the AI 2025 course at Sitare University — lecture notes, algorithms, assignments, and resources, organized so anyone can learn from them.**

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Made at Sitare University](https://img.shields.io/badge/Course-Sitare%20University%20AI%202025-blue.svg)](#-credits)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#-want-to-contribute)
[![Last Updated](https://img.shields.io/badge/status-actively%20updated-success.svg)](#)

---

## 👋 About This Repo

This isn't just a folder of PDFs — it's a running notebook of the AI 2025 journey: lecture notes, worked algorithms, assignments, and the occasional "aha!" moment, kept organized topic-by-topic so it's actually useful to revisit (or to anyone studying the same material).

If you're in the course, self-studying, or just curious about AI — everything here is free to use.

## 📋 Table of Contents

- [What's Inside](#-whats-inside)
- [Repository Structure](#-repository-structure)
- [Topics Covered](#-topics-covered)
- [Running the Code](#-running-the-code)
- [Tech Stack](#️-tech-stack)
- [Progress Tracker](#-progress-tracker)
- [Want to Contribute?](#-want-to-contribute)
- [Credits](#-credits)
- [License](#-license)
- [Connect](#-connect)

## 🌱 What's Inside

| | |
|---|---|
| 🗺️ **Course Roadmap** | Where the course is heading, organized week by week |
| 📓 **Lecture Notes** | Personal takeaways, diagrams, and explanations from class |
| 💻 **From-Scratch Implementations** | Working Python for the core algorithms — BFS, A*, minimax, regression, Naïve Bayes, k-means |
| ✍️ **Assignments & Challenges** | Coursework and self-set problems |
| 🔗 **Resources** | Links, readings, and tools worth bookmarking |

## 📁 Repository Structure

```
Artificial_Intelligence_2025/
├── 01-foundations/
│   └── foundations-and-history-of-ai.pdf
├── 02-search-algorithms/
│   ├── uninformed-search.pdf
│   ├── search-bfs.pdf
│   ├── search-dfs.pdf
│   ├── search-greedy-bfs.pdf
│   ├── search-a-star.pdf
│   ├── adversarial-search.pdf
│   ├── csp.pdf
│   └── code/                      # ← runnable implementations
│       ├── bfs.py
│       ├── a_star.py
│       ├── minimax.py
│       └── README.md
├── 03-probabilistic-learning/
│   ├── mle-vs-map.pdf
│   ├── naive-bayes.pdf
│   └── code/
│       ├── naive_bayes.py
│       └── README.md
├── 04-machine-learning/
│   ├── linear-regression.pdf
│   ├── logistic-regression.pdf
│   ├── k-means-clustering.pdf
│   └── code/
│       ├── linear_regression.py
│       ├── logistic_regression.py
│       ├── kmeans.py
│       └── README.md
├── 05-deep-learning-nlp/
│   └── transformers-bert.pdf
├── assignments/
│   └── assignment-1.pdf
├── requirements.txt
├── LICENSE
└── README.md
```

> Renaming to lowercase-with-hyphens and grouping by topic makes files easier to link to, search, and reference from the README — see the reorganization guide for the exact commands.

## 📚 Topics Covered

### Foundations
| Topic | Notes |
|---|---|
| Foundations & History of AI | [`01-foundations/foundations-and-history-of-ai.pdf`](01-foundations/foundations-and-history-of-ai.pdf) |

### Search Algorithms
| Topic | Notes | Code |
|---|---|---|
| Uninformed Search | [`uninformed-search.pdf`](02-search-algorithms/uninformed-search.pdf) | — |
| Breadth-First Search | [`search-bfs.pdf`](02-search-algorithms/search-bfs.pdf) | [`bfs.py`](02-search-algorithms/code/bfs.py) |
| Depth-First Search | [`search-dfs.pdf`](02-search-algorithms/search-dfs.pdf) | — |
| Greedy Best-First Search | [`search-greedy-bfs.pdf`](02-search-algorithms/search-greedy-bfs.pdf) | — |
| A* Search | [`search-a-star.pdf`](02-search-algorithms/search-a-star.pdf) | [`a_star.py`](02-search-algorithms/code/a_star.py) |
| Adversarial Search (Minimax) | [`adversarial-search.pdf`](02-search-algorithms/adversarial-search.pdf) | [`minimax.py`](02-search-algorithms/code/minimax.py) |
| Constraint Satisfaction Problems | [`csp.pdf`](02-search-algorithms/csp.pdf) | — |

### Probabilistic & Statistical Learning
| Topic | Notes | Code |
|---|---|---|
| MLE vs MAP | [`mle-vs-map.pdf`](03-probabilistic-learning/mle-vs-map.pdf) | — |
| Naïve Bayes | [`naive-bayes.pdf`](03-probabilistic-learning/naive-bayes.pdf) | [`naive_bayes.py`](03-probabilistic-learning/code/naive_bayes.py) |

### Machine Learning
| Topic | Notes | Code |
|---|---|---|
| Linear Regression | [`linear-regression.pdf`](04-machine-learning/linear-regression.pdf) | [`linear_regression.py`](04-machine-learning/code/linear_regression.py) |
| Logistic Regression | [`logistic-regression.pdf`](04-machine-learning/logistic-regression.pdf) | [`logistic_regression.py`](04-machine-learning/code/logistic_regression.py) |
| K-Means Clustering | [`k-means-clustering.pdf`](04-machine-learning/k-means-clustering.pdf) | [`kmeans.py`](04-machine-learning/code/kmeans.py) |

### Deep Learning & NLP
| Topic | Notes |
|---|---|
| Transformers & BERT | [`05-deep-learning-nlp/transformers-bert.pdf`](05-deep-learning-nlp/transformers-bert.pdf) |

### Assignments
| Assignment | Link |
|---|---|
| Assignment 1 | [`assignments/assignment-1.pdf`](assignments/assignment-1.pdf) |

## 💻 Running the Code

Every algorithm in the tables above marked with a `.py` link is implemented **from scratch** — no scikit-learn, no black boxes. Each one runs standalone and prints its own demo.

```bash
# Clone it
git clone https://github.com/Manoj-Dewda/Artificial_Intelligence_2025.git
cd Artificial_Intelligence_2025

# Install the one dependency (NumPy) — search algorithms need nothing at all
pip install -r requirements.txt

# Run any implementation directly
python3 02-search-algorithms/code/a_star.py
python3 04-machine-learning/code/linear_regression.py
```

Each `code/` folder has its own README explaining the algorithm, sample output, and complexity notes.

**Verified correctness:** the implementations check themselves where possible — gradient-descent linear regression is compared against the closed-form normal equation, minimax self-plays to a forced draw, and k-means recovers known cluster centers.

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

Deliberately minimal — Python 3.8+ and NumPy. The point of these implementations is to show the mathematics working, not to wrap a library call.

## ✅ Progress Tracker

**Notes**

- [x] Foundations & history of AI
- [x] Search algorithms (uninformed → informed → adversarial → CSP)
- [x] Probabilistic learning (MLE/MAP, Naïve Bayes)
- [x] Core ML (linear/logistic regression, k-means)
- [x] Transformers & BERT
- [ ] Neural networks / deep learning fundamentals
- [ ] Reinforcement learning

**Implementations**

- [x] BFS, A*, Minimax with alpha-beta pruning
- [x] Linear & logistic regression (gradient descent, from scratch)
- [x] Naïve Bayes (Gaussian + Multinomial)
- [x] K-Means with k-means++ initialization
- [ ] CSP solver with backtracking + constraint propagation
- [ ] Neural network from scratch (forward + backprop)
- [ ] Capstone project

*(Updated as the semester progresses.)*

## 🤝 Want to Contribute?

1. Fork the repo
2. Add your notes, fixes, or a solved assignment variant
3. Keep new files inside the right topic folder (or propose a new one)
4. Open a pull request — even small typo fixes are welcome

Got a question, a correction, or a cool discovery? Open an [issue](../../issues) — learning is better together.

## 🫶 Credits

Built while taking the AI 2025 course. Grateful to the course instructor — most of the material here is adapted from the guidance and original curriculum of the **Sitare University AI Course**.

Reuse or share anything here freely — no attribution required, though it's always appreciated.

## 📄 License

This repository is licensed under [CC BY 4.0](LICENSE) — you're free to share and adapt the material, even commercially, with attribution appreciated but not required.

## 📬 Connect

Questions, ideas, or feedback? Open an issue or reach out directly.

— Manoj Dewda
