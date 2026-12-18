"""Metropolis-Hastings baseline for xiangqi (see adversarial_endgames.chess.baselines.mcmc).

    python -m adversarial_endgames.xiangqi.baselines.mcmc --nodes 400 --num-pieces 5 --budget 2048000 --name my_run
"""

import random

from tqdm import trange

from adversarial_endgames.experiment import STEPS_PER_LOG_STEP, load_checkpoint, log_interval, save_checkpoint
from adversarial_endgames.xiangqi.baselines.common import (baseline_parser, calculate_reward, is_adversarial,
                                                           log_samples, parse_args, run_outputs)
from adversarial_endgames.xiangqi.common import oracle_and_engine
from adversarial_endgames.xiangqi.positions import propose, random_position

CHECKPOINT_FILE = "mcmc_checkpoint.pkl"


def load_state(path, args):
    """(first step, accepted count, current FEN)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 1, 0, random_position(args.num_pieces)
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at step {checkpoint['iteration'] + 1} from {checkpoint['fen']}, "
          f"{checkpoint['accept_count']} accepted")
    return checkpoint["iteration"] + 1, checkpoint["accept_count"], checkpoint["fen"]


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    with oracle_and_engine(args) as nodes:
        start_step, accepted, current = load_state(checkpoint, args)
        current_reward, _ = calculate_reward(current, nodes, args)
        samples = []

        for step in trange(start_step, args.budget + 1):
            proposal = propose(current)
            proposal_reward, engine_move = calculate_reward(proposal, nodes, args)

            if random.random() < min(1.0, proposal_reward / current_reward):
                current, current_reward = proposal, proposal_reward
                accepted += 1

            if step > args.burn_in and is_adversarial(proposal_reward, args):
                samples.append((proposal, proposal_reward, engine_move))

            if step % log_interval(args.log_frequency) == 0 and samples:
                log_samples(logger, samples, step // STEPS_PER_LOG_STEP, args,
                            {"mcmc/acceptance_rate": accepted / step})
                samples = []
                save_checkpoint(checkpoint, {"iteration": step, "fen": current,
                                             "accept_count": accepted, "random_state": random.getstate()})
    logger.close()


def main():
    parser = baseline_parser("Metropolis-Hastings baseline for adversarial xiangqi positions.",
                             budget_default=1_000_000_000, budget_help="Proposals to generate.")
    run(parse_args(parser))


if __name__ == "__main__":
    main()
