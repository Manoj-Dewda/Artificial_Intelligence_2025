"""
A* Search
---------
Finds the shortest path on a 2D grid, using Manhattan distance as the heuristic.
'#' cells are walls/obstacles and cannot be entered.

Run:
    python a_star.py
"""

import heapq


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(pos, grid):
    rows, cols = len(grid), len(grid[0])
    r, c = pos
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#":
            yield (nr, nc)


def a_star(grid, start, goal):
    open_set = [(manhattan(start, goal), 0, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, cost, current = heapq.heappop(open_set)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return list(reversed(path)), g_score[goal]

        for nxt in neighbors(current, grid):
            tentative_g = g_score[current] + 1
            if nxt not in g_score or tentative_g < g_score[nxt]:
                g_score[nxt] = tentative_g
                came_from[nxt] = current
                f_score = tentative_g + manhattan(nxt, goal)
                heapq.heappush(open_set, (f_score, tentative_g, nxt))

    return None, float("inf")


if __name__ == "__main__":
    grid = [
        list("....."),
        list(".###."),
        list("....."),
        list(".#.#."),
        list("....."),
    ]
    start, goal = (0, 0), (4, 4)

    path, cost = a_star(grid, start, goal)

    if path:
        print(f"Path found (cost={cost}): {path}")
        # Visualize it
        display = [row[:] for row in grid]
        for r, c in path:
            display[r][c] = "*"
        display[start[0]][start[1]] = "S"
        display[goal[0]][goal[1]] = "G"
        print("\n".join("".join(row) for row in display))
    else:
        print("No path found.")
