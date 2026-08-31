import numpy as np

from moves import move


def line_monotonicity(values):
    inc = sum(max(0, values[i + 1] - values[i]) for i in range(3))
    dec = sum(max(0, values[i] - values[i + 1]) for i in range(3))
    return -min(inc, dec)


def monotonicity(board):
    total = 0

    for r in range(4):
        total += line_monotonicity(board[r])

    for c in range(4):
        total += line_monotonicity(board[:, c])

    return total


def smoothness(board):
    total = 0

    for r in range(4):
        for c in range(3):
            total -= abs(int(board[r, c]) - int(board[r, c + 1]))

    for c in range(4):
        for r in range(3):
            total -= abs(int(board[r, c]) - int(board[r + 1, c]))

    return total


def empty_count(board):
    return int(np.sum(board == 0))


def max_corner(board):
    max_val = board.max()

    if max_val > 0 and board[3, 3] == max_val:
        return max_val

    return 0


def score_board(board):
    return (
        1.0 * monotonicity(board)
        + 0.1 * smoothness(board)
        + 2.7 * empty_count(board)
        + 1.0 * max_corner(board)
    )


def choose_action(env):
    best_action = None
    best_score = -float("inf")

    for action in range(4):
        new_board, _, changed = move(env.board, action)

        if not changed:
            continue

        s = score_board(new_board)

        if s > best_score:
            best_score = s
            best_action = action

    return best_action
