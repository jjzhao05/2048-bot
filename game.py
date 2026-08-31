import numpy as np

from moves import move


def to_value(exp):
    return 2 ** int(exp) if exp > 0 else 0

class Game2048Env:
    def __init__(self):
        self.board = np.zeros((4, 4), dtype=int)
        self.score = 0
        self.steps = 0

    def reset(self):
        self.board = np.zeros((4, 4), dtype=int)
        self.score = 0
        self.steps = 0

        self.spawn_tile()
        self.spawn_tile()

        return self.board.copy()

    def spawn_tile(self):
        empty_cells = list(zip(*np.where(self.board == 0)))

        if not empty_cells:
            return

        row, col = empty_cells[np.random.randint(len(empty_cells))]

        if np.random.random() < 0.9:
            self.board[row, col] = 1
        else:
            self.board[row, col] = 2

    def step(self, action):
        self.steps += 1
        new_board, score_gained, changed = move(self.board, action)

        if not changed:
            reward = -10
            done = self.is_game_over()

            info = {
                "score": self.score,
                "valid": False,
                "max_tile": to_value(self.board.max())
            }

            return self.board.copy(), reward, done, info

        self.board = new_board
        self.score += score_gained

        self.spawn_tile()

        done = self.is_game_over()
        reward = score_gained

        info = {
            "score": self.score,
            "valid": True,
            "max_tile": to_value(self.board.max())
        }

        return self.board.copy(), reward, done, info

    def get_valid_actions(self):
        valid_actions = []

        for action in range(4):
            _, _, changed = move(self.board, action)

            if changed:
                valid_actions.append(action)

        return valid_actions

    def is_game_over(self):
        return len(self.get_valid_actions()) == 0

    def render(self):
        print()
        print(self.board)
        print("Score:", self.score)
        print("Valid actions:", self.get_valid_actions())