"""
Breadth-First Search (BFS)
--------------------------
Finds the shortest path (fewest edges) between two nodes in an unweighted graph.

Run:
    python bfs.py
"""

from collections import deque


def bfs(graph, start, goal):
    """Return the shortest path from start to goal as a list of nodes, or None."""
    if start == goal:
        return [start]

    visited = {start}
    queue = deque([[start]])

    while queue:
        path = queue.popleft()
        node = path[-1]

        for neighbor in graph.get(node, []):
            if neighbor in visited:
                continue
            new_path = path + [neighbor]
            if neighbor == goal:
                return new_path
            visited.add(neighbor)
            queue.append(new_path)

    return None  # no path found


if __name__ == "__main__":
    # Example graph (like a small map / state space)
    graph = {
        "A": ["B", "C"],
        "B": ["A", "D", "E"],
        "C": ["A", "F"],
        "D": ["B"],
        "E": ["B", "F"],
        "F": ["C", "E", "G"],
        "G": ["F"],
    }

    start, goal = "A", "G"
    path = bfs(graph, start, goal)

    if path:
        print(f"Shortest path from {start} to {goal}: {' -> '.join(path)}")
        print(f"Number of edges: {len(path) - 1}")
    else:
        print(f"No path found from {start} to {goal}")
