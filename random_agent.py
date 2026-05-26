import numpy as np


def choose_action(env):
    valid_actions = env.get_valid_actions()

    if not valid_actions:
        return None

    return int(np.random.choice(valid_actions))