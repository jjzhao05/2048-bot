import numpy as np

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

def merge_row_left(row):
    nonzero = row[row != 0]

    merged_row = []
    score_gained = 0
    i = 0

    while i < len(nonzero):
        if i + 1 < len(nonzero) and nonzero[i] == nonzero[i + 1]:
            merged_value = nonzero[i] + 1
            merged_row.append(merged_value)
            score_gained += 2 ** merged_value
            i += 2
        else:
            merged_row.append(nonzero[i])
            i += 1

    while len(merged_row) < 4:
        merged_row.append(0)

    return np.array(merged_row, dtype=int), score_gained


def move_left(board):
    new_board = np.zeros_like(board)
    total_score = 0

    for r in range(4):
        new_board[r], score = merge_row_left(board[r])
        total_score += score

    changed = not np.array_equal(board, new_board)
    return new_board, total_score, changed


def move_right(board):
    flipped = np.fliplr(board)
    moved, score, changed = move_left(flipped)
    return np.fliplr(moved), score, changed


def move_up(board):
    transposed = board.T
    moved, score, changed = move_left(transposed)
    return moved.T, score, changed


def move_down(board):
    transposed = board.T
    moved, score, changed = move_right(transposed)
    return moved.T, score, changed


def move(board, action):
    if action == UP:
        return move_up(board)

    if action == RIGHT:
        return move_right(board)

    if action == DOWN:
        return move_down(board)

    if action == LEFT:
        return move_left(board)

    raise ValueError(f"Invalid action: {action}")