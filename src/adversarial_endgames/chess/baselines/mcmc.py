"""Metropolis-Hastings baseline for chess.

A single chain over positions with the symmetric proposal kernel
(adversarial_endgames.chess.positions.propose), accepting a proposal with probability
min(1, reward_proposed / reward_current). Every proposal is one step; every
adversarial proposal is recorded, accepted or not.
"""

import random

import chess
from tqdm import trange

from adversarial_endgames.chess.baselines.common import (baseline_parser, calculate_reward, is_adversarial, log_samples,
                                                         parse_args, run_outputs)
from adversarial_endgames.chess.common import oracle_and_engine
from adversarial_endgames.chess.positions import propose, random_position
from adversarial_endgames.experiment import STEPS_PER_LOG_STEP, load_checkpoint, log_interval, save_checkpoint

CHECKPOINT_FILE = "mcmc_checkpoint.pkl"


def load_state(path, args):
    """(first step, accepted count, current board)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 1, 0, random_position(args.num_pieces)
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at step {checkpoint['iteration'] + 1} from {checkpoint['board_fen']}, "
          f"{checkpoint['accept_count']} accepted")
    return checkpoint["iteration"] + 1, checkpoint["accept_count"], chess.Board(checkpoint["board_fen"])


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    with oracle_and_engine(args) as limit:
        start_step, accepted, current = load_state(checkpoint, args)
        current_reward, _ = calculate_reward(current, limit, args)
        samples = []

        for step in trange(start_step, args.budget + 1):
            proposal = propose(current)
            proposal_reward, engine_move = calculate_reward(proposal, limit, args)

            if random.random() < min(1.0, proposal_reward / current_reward):
                current, current_reward = proposal, proposal_reward
                accepted += 1

            if step > args.burn_in and is_adversarial(proposal_reward, args):
                samples.append((proposal.copy(), proposal_reward, engine_move))

            if step % log_interval(args.log_frequency) == 0 and samples:
                log_samples(logger, samples, step // STEPS_PER_LOG_STEP, args,
                            {"mcmc/acceptance_rate": accepted / step})
                samples = []
                save_checkpoint(checkpoint, {"iteration": step, "board_fen": current.fen(),
                                             "accept_count": accepted, "random_state": random.getstate()})
    logger.close()


def main():
    parser = baseline_parser("Metropolis-Hastings baseline for adversarial chess positions.",
                             budget_default=1_000_000_000, budget_help="Proposals to generate.")
    run(parse_args(parser))


if __name__ == "__main__":
    main()
