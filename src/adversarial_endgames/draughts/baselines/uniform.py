"""Uniform-sampling baseline for draughts.

Each step scores an independent random position (positions.random_position).
Every step counts toward the budget; only playable positions cost an engine
query, and their share is logged as uniform/valid_rate.

    python -m adversarial_endgames.draughts.baselines.uniform --nodes 400 --num-pieces 5 --budget 2048000 --name my_run
"""

import random

from tqdm import trange

from adversarial_endgames.draughts.baselines.common import (baseline_parser, calculate_reward, is_adversarial,
                                                            log_samples, parse_args, query_used, run_outputs)
from adversarial_endgames.draughts.common import oracle_and_engine
from adversarial_endgames.draughts.positions import random_position
from adversarial_endgames.experiment import STEPS_PER_LOG_STEP, load_checkpoint, log_interval, save_checkpoint

CHECKPOINT_FILE = "uniform_checkpoint.pkl"


def load_state(path, args):
    """(first step, number of positions that cost a query)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 1, 0
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at step {checkpoint['iteration'] + 1}, {checkpoint['valid_count']} valid so far")
    return checkpoint["iteration"] + 1, checkpoint["valid_count"]


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    with oracle_and_engine(args) as limit:
        start_step, valid = load_state(checkpoint, args)
        samples = []

        for step in trange(start_step, args.budget + 1):
            board = random_position(args.num_pieces)
            reward, engine_move = calculate_reward(board, limit, args)
            if query_used(reward, engine_move):
                valid += 1

            if step > args.burn_in and is_adversarial(reward, args):
                samples.append((board, reward, engine_move))

            if step % log_interval(args.log_frequency) == 0 and samples:
                log_samples(logger, samples, step // STEPS_PER_LOG_STEP, args, {"uniform/valid_rate": valid / step})
                samples = []
                save_checkpoint(checkpoint, {"iteration": step, "valid_count": valid,
                                             "random_state": random.getstate()})
    logger.close()


def main():
    parser = baseline_parser("Uniform-sampling baseline for adversarial draughts positions.",
                             budget_default=1_000_000_000, budget_help="Positions to sample.")
    run(parse_args(parser))


if __name__ == "__main__":
    main()
