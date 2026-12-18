"""AS-LE, the proposed search method, for chess.

AS-LE exploits the clustering of adversarial positions (see adversarial_endgames.chess.density).
It keeps a frontier: a stack of unvisited neighbors of adversarial positions
found so far. Each step evaluates one position:

  1. the most recently added frontier position not yet visited, or, when the
     frontier is empty,
  2. a global-discovery position (--discovery: a fresh uniform sample, or the
     legacy short random walk), after which the visited set is reset.

Whenever the evaluated position fools the engine, all its neighbors
(adversarial_endgames.chess.positions.expand_neighbors) are pushed onto the frontier, so the
search exhausts each adversarial cluster before moving on.

    python -m adversarial_endgames.chess.asle --engine Stockfish --nodes 400 --num-pieces 5 \
        --budget 2048000 --log-frequency 20 --name my_run

Note: the frontier and visited set are not checkpointed; a resumed run
starts with an empty frontier.
"""

import argparse
import random

import chess
from tqdm import trange

from adversarial_endgames.chess.common import add_chess_args, check_chess_args, oracle_and_engine, setting
from adversarial_endgames.chess.positions import (engine_is_fooled, expand_neighbors, is_playable, move_label, propose,
                                                  random_playable_position, random_position)
from adversarial_endgames.experiment import (STEPS_PER_LOG_STEP, add_discovery_arg, add_run_args, check_discovery_mode,
                                             checkpoint_path, load_checkpoint, log_interval, save_checkpoint)
from adversarial_endgames.run_logger import RunLogger

# Frontier size above which every other entry is dropped, bounding memory when
# adversarial positions are dense.
MAX_FRONTIER = 10_000
# AS-LE shares the MH checkpoint file name for historical reasons.
CHECKPOINT_FILE = "mcmc_checkpoint.pkl"


def discovery_position(board, num_pieces, mode):
    """Next position to evaluate when the frontier is empty (see --discovery)."""
    if mode == "uniform":
        return random_playable_position(num_pieces)
    # Legacy "walk": at least 3 proposal steps from the last evaluated position.
    proposal = propose(board)
    steps = 1
    while steps < 3 or not is_playable(proposal):
        proposal = propose(proposal)
        steps += 1
    return proposal


def load_state(path, args):
    """(first step, current board) from the checkpoint, or a fresh start."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 1, random_position(args.num_pieces)
    check_discovery_mode(checkpoint, args)
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at step {checkpoint['iteration'] + 1} from {checkpoint['board_fen']}")
    return checkpoint["iteration"] + 1, chess.Board(checkpoint["board_fen"])


def save_state(path, step, board, discovery):
    save_checkpoint(path, {
        "iteration": step,
        "board_fen": board.fen(),
        "random_state": random.getstate(),
        "discovery": discovery,
    })


def run(args):
    run_setting = setting(args)
    checkpoint = checkpoint_path(run_setting, args.name, CHECKPOINT_FILE)
    start_step, current = load_state(checkpoint, args)
    logger = RunLogger(run_setting, args.name)

    with oracle_and_engine(args) as limit:
        adversarial = []  # (fen, move label) found since the last results write
        frontier = []
        visited = set()
        consecutive_failures = 0

        for step in trange(start_step, args.budget + 1):
            candidate = None

            # Restart-frequency ablation: after --restart-after consecutive
            # non-adversarial evaluations, abandon the local search and draw a
            # fresh uniform sample (cf. RRHC's restart-on-stall). With 0 (the
            # default) AS-LE restarts only once the frontier is exhausted.
            if args.restart_after > 0 and consecutive_failures >= args.restart_after:
                frontier.clear()
                visited.clear()
                consecutive_failures = 0
                candidate = random_playable_position(args.num_pieces)

            while candidate is None and frontier:
                position = frontier.pop()
                if position.fen() not in visited:
                    candidate = position

            if len(frontier) > MAX_FRONTIER:
                frontier = frontier[::2]

            if candidate is None:
                visited.clear()
                candidate = discovery_position(current, args.num_pieces, args.discovery)

            current = candidate
            assert is_playable(current)
            visited.add(current.fen())
            fooled, engine_move = engine_is_fooled(current, limit)
            consecutive_failures = 0 if fooled else consecutive_failures + 1

            if step > args.burn_in and fooled:
                adversarial.append((current.fen(), move_label(engine_move)))
                expand_neighbors(current, frontier, args.transform_prob)

            if step % log_interval(args.log_frequency) == 0 and adversarial:
                logger.log_adversarial(adversarial, step // STEPS_PER_LOG_STEP, args.log_frequency)
                adversarial = []
                save_state(checkpoint, step, current, args.discovery)

    logger.close()


def main():
    parser = argparse.ArgumentParser(description="AS-LE search for adversarial chess positions.")
    add_run_args(parser, budget_default=1_000_000_000,
                 budget_help="Positions to evaluate (one engine query each).")
    add_chess_args(parser)
    add_discovery_arg(parser)
    parser.add_argument("--transform-prob", type=float, default=0.1,
                        help="Probability that a relocated piece is also replaced by a random piece when "
                             "expanding neighbors (0.1 in the paper; swept in the transform ablation).")
    parser.add_argument("--restart-after", type=int, default=0,
                        help="If >0, abandon the local search and draw a fresh uniform sample after this many "
                             "consecutive non-adversarial evaluations (restart-frequency ablation; e.g. 1024 "
                             "mimics RRHC). 0 restarts only when the frontier is exhausted.")
    args = parser.parse_args()
    check_chess_args(parser, args)
    print(args)
    run(args)


if __name__ == "__main__":
    main()
