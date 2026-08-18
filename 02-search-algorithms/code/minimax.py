"""
Minimax with Alpha-Beta Pruning
-------------------------------
Adversarial search on Tic-Tac-Toe. 'X' is the maximizing player, 'O' minimizes.
The agent plays perfectly, so it can never be beaten.

Run:
    python minimax.py
"""

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
    (0, 4, 8), (2, 4, 6),              # diagonals
]


def winner(board):
    """Return 'X', 'O', or None."""
    for a, b, c in WIN_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_full(board):
    return " " not in board


def minimax(board, is_max, alpha=float("-inf"), beta=float("inf"), depth=0):
    """Return (score, best_move). Score is +10/-10 adjusted by depth so the
    agent prefers winning sooner and losing later."""
    win = winner(board)
    if win == "X":
        return 10 - depth, None
    if win == "O":
        return depth - 10, None
    if is_full(board):
        return 0, None

    best_move = None

    if is_max:
        best_score = float("-inf")
        for i in range(9):
            if board[i] != " ":
                continue
            board[i] = "X"
            score, _ = minimax(board, False, alpha, beta, depth + 1)
            board[i] = " "
            if score > best_score:
                best_score, best_move = score, i
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break  # prune
        return best_score, best_move
    else:
        best_score = float("inf")
        for i in range(9):
            if board[i] != " ":
                continue
            board[i] = "O"
            score, _ = minimax(board, True, alpha, beta, depth + 1)
            board[i] = " "
            if score < best_score:
                best_score, best_move = score, i
            beta = min(beta, best_score)
            if beta <= alpha:
                break  # prune
        return best_score, best_move


def show(board):
    for r in range(0, 9, 3):
        print(" " + " | ".join(board[r:r + 3]))
        if r < 6:
            print("---+---+---")
    print()


if __name__ == "__main__":
    # Self-play: two perfect players should always draw.
    board = [" "] * 9
    turn_is_x = True

    print("Perfect play vs perfect play (expected result: draw)\n")
    while winner(board) is None and not is_full(board):
        _, move = minimax(board, turn_is_x)
        board[move] = "X" if turn_is_x else "O"
        turn_is_x = not turn_is_x

    show(board)
    result = winner(board)
    print(f"Result: {result + ' wins' if result else 'Draw'}")
