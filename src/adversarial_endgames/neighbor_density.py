"""Driver for the neighbor-density measurement, shared by all games.

The measurement tests whether adversarial positions cluster. It repeatedly
draws a random "regular" position (one the engine plays correctly) and a
random "adversarial" one (one where it blunders), and for each records the
percentage of its one-piece-relocation neighbors that are also adversarial.
If blunders cluster, adversarial positions have far denser adversarial
neighborhoods than regular ones; this is what motivates AS-LE's local search.

Output: <output root>/density/<setting>/{regular,adversarial}_densities.csv,
one "<fen>, <engine move>, <density percent>, " line per sampled position.
"""

import argparse
import os

from tqdm import trange

from adversarial_endgames.paths import output_dir

REGULAR_FILE = "regular_densities.csv"
ADVERSARIAL_FILE = "adversarial_densities.csv"


def write_points(points, path, filename):
    with open(os.path.join(path, filename), "w") as f:
        f.writelines(f"{fen}, {move}, {density}, \n" for fen, move, density in points)


def read_points(path, filename):
    filepath = os.path.join(path, filename)
    if not os.path.exists(filepath):
        return []
    points = []
    with open(filepath) as f:
        for line in f:
            parts = line.split(", ")
            if len(parts) >= 3:
                points.append((parts[0], parts[1], float(parts[2])))
    return points


def measure(setting, max_points, resume, sample_point):
    """Collect density points until each file holds max_points of them.

    sample_point(adversarial) draws a random regular (False) or adversarial
    (True) position and returns (fen, engine move, density percent). Files are
    rewritten every two points so a killed job loses little work.
    """
    path = output_dir("density", setting)
    regular, adversarial = [], []
    if resume:
        regular = read_points(path, REGULAR_FILE)
        adversarial = read_points(path, ADVERSARIAL_FILE)
        # A killed job may leave the two files one point apart; truncate to the
        # shorter so each iteration always appends one point to each.
        resume_count = min(len(regular), len(adversarial))
        regular, adversarial = regular[:resume_count], adversarial[:resume_count]
        if resume_count > 0:
            print(f"Resuming from {resume_count} existing density points")

    for _ in trange(len(regular) + 1, max_points + 1):
        regular.append(sample_point(False))
        adversarial.append(sample_point(True))
        if len(regular) % 2 == 0:
            write_points(regular, path, REGULAR_FILE)
            write_points(adversarial, path, ADVERSARIAL_FILE)

    write_points(regular, path, REGULAR_FILE)
    write_points(adversarial, path, ADVERSARIAL_FILE)


def add_density_args(parser):
    parser.add_argument("--max-points", type=int, default=1_000_000_000,
                        help="Stop once this many regular and adversarial points are recorded.")
    parser.add_argument("--neighbors-per-point", type=int, default=1000,
                        help="Neighbors scored per sampled position (all of them if fewer).")
    parser.add_argument("--num-pieces", type=int, default=5)
    parser.add_argument("--nodes", type=int, default=400, help="Node budget of the engine under test.")
    parser.add_argument("--resume", default=False, action=argparse.BooleanOptionalAction,
                        help="Append to the existing density files instead of overwriting them.")
    return parser
