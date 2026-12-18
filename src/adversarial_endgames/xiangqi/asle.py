"""AS-LE, the proposed search method, for xiangqi (see adversarial_endgames.chess.asle).

    python -m adversarial_endgames.xiangqi.asle --nodes 400 --num-pieces 5 --budget 2048000 \
        --log-frequency 20 --name my_run

Unlike the chess version there is no --transform-prob (neighbors are
transformed with probability 1/10) and no --restart-after.
"""

import argparse
import random

from tqdm import trange

from adversarial_endgames.experiment import (STEPS_PER_LOG_STEP, add_discovery_arg, add_run_args, check_discovery_mode,
                                             checkpoint_path, load_checkpoint, log_interval, save_checkpoint)
from adversarial_endgames.run_logger import RunLogger
from adversarial_endgames.xiangqi.common import add_xiangqi_args, oracle_and_engine, setting
from adversarial_endgames.xiangqi.positions import (engine_is_fooled, expand_neighbors, is_playable, move_label,
                                                    propose, random_playable_position, random_position)

MAX_FRONTIER = 10_000
CHECKPOINT_FILE = "mcmc_checkpoint.pkl"


def discovery_position(fen, num_pieces, mode):
    """Next position to evaluate when the frontier is empty (see --discovery)."""
    if mode == "uniform":
        return random_playable_position(num_pieces)
    proposal = propose(fen)
    steps = 1
    while steps < 3 or not is_playable(proposal):
        proposal = propose(proposal)
        steps += 1
    return proposal


def load_state(path, args):
    """(first step, current FEN). Checks the discovery mode before any engine starts."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 1, random_position(args.num_pieces)
    check_discovery_mode(checkpoint, args)
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at step {checkpoint['iteration'] + 1} from {checkpoint['fen']}")
    return checkpoint["iteration"] + 1, checkpoint["fen"]


def run(args):
    run_setting = setting(args)
    checkpoint = checkpoint_path(run_setting, args.name, CHECKPOINT_FILE)
    start_step, current = load_state(checkpoint, args)
    logger = RunLogger(run_setting, args.name)

    with oracle_and_engine(args) as nodes:
        adversarial = []
        frontier = []
        visited = set()

        for step in trange(start_step, args.budget + 1):
            candidate = None
            while frontier and candidate is None:
                fen = frontier.pop()
                if fen not in visited:
                    candidate = fen

            if len(frontier) > MAX_FRONTIER:
                frontier = frontier[::2]

            if candidate is None:
                visited.clear()
                candidate = discovery_position(current, args.num_pieces, args.discovery)

            current = candidate
            assert is_playable(current)
            visited.add(current)
            fooled, engine_move = engine_is_fooled(current, nodes)

            if step > args.burn_in and fooled:
                adversarial.append((current, move_label(engine_move)))
                expand_neighbors(current, frontier)

            if step % log_interval(args.log_frequency) == 0 and adversarial:
                logger.log_adversarial(adversarial, step // STEPS_PER_LOG_STEP, args.log_frequency)
                adversarial = []
                save_checkpoint(checkpoint, {"iteration": step, "fen": current,
                                             "random_state": random.getstate(), "discovery": args.discovery})
    logger.close()


def main():
    parser = argparse.ArgumentParser(description="AS-LE search for adversarial xiangqi positions.")
    add_run_args(parser, budget_default=1_000_000_000,
                 budget_help="Positions to evaluate (one engine query each).")
    add_xiangqi_args(parser)
    add_discovery_arg(parser)
    args = parser.parse_args()
    print(args)
    run(args)


if __name__ == "__main__":
    main()
