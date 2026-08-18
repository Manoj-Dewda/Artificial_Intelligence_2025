# Search Algorithms — Implementations

Python implementations of the search algorithms covered in the notes in this folder. No external dependencies — pure standard library.

## Files

| File | Algorithm | Key idea |
|---|---|---|
| [`bfs.py`](bfs.py) | Breadth-First Search | Explores level by level with a FIFO queue; guarantees the fewest-edges path in an unweighted graph |
| [`a_star.py`](a_star.py) | A* Search | Best-first search on `f(n) = g(n) + h(n)`, using Manhattan distance as an admissible heuristic on a grid |
| [`minimax.py`](minimax.py) | Minimax + Alpha-Beta | Adversarial search on Tic-Tac-Toe; alpha-beta prunes branches that can't affect the result |

## Running them

```bash
python3 bfs.py
python3 a_star.py
python3 minimax.py
```

## Sample output

**`bfs.py`** — shortest path through a small graph:

```
Shortest path from A to G: A -> C -> F -> G
Number of edges: 3
```

**`a_star.py`** — path found around obstacles, with the route drawn on the grid (`S` start, `G` goal, `*` path, `#` wall):

```
Path found (cost=8)
S****
.###*
....*
.#.#*
....G
```

**`minimax.py`** — two perfect players self-playing; the game is a forced draw, which is the correctness check:

```
 X | X | O
---+---+---
 O | O | X
---+---+---
 X | O | X

Result: Draw
```

## Notes on complexity

| Algorithm | Time | Space | Optimal? |
|---|---|---|---|
| BFS | O(b^d) | O(b^d) | Yes (unweighted) |
| A* | O(b^d) worst case | O(b^d) | Yes, if the heuristic is admissible |
| Minimax | O(b^m) | O(bm) | Yes (with perfect play assumed) |
| Minimax + alpha-beta | O(b^(m/2)) best case | O(bm) | Yes — pruning never changes the result, only the speed |

Manhattan distance is admissible on a 4-connected grid because it never overestimates the true remaining cost — that's what keeps A* optimal here.

## Things worth trying next

- Swap A*'s heuristic for Euclidean distance, or `h = 0` (which reduces it to Dijkstra/uniform-cost) and compare how many nodes get expanded
- Add iterative-deepening DFS and compare its memory use against BFS
- Extend minimax to Connect Four, where the search depth actually needs a cutoff and an evaluation function
