import csv
import os

FIELDS = ["agent", "score", "max_tile", "steps", "seconds"]


def log_game(path, agent, score, max_tile, steps, seconds):
    d = os.path.dirname(path)

    if d:
        os.makedirs(d, exist_ok=True)

    exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)

        if not exists:
            writer.writerow(FIELDS)

        writer.writerow([agent, score, max_tile, steps, seconds])
