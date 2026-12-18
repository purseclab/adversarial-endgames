"""Simulated annealing baseline for chess.

Identical to Metropolis-Hastings (adversarial_endgames.chess.baselines.mcmc) except for the
acceptance rule:

    MH:  accept with probability min(1, r_proposed / r_current)
    SA:  accept with probability min(1, exp((r_proposed - r_current) / T)),

with the temperature cooling as T(step) = max(T_min, T_init * decay**step).
At high T SA accepts worse positions freely; as T -> 0 it becomes greedy
hill climbing.
"""

import random

import chess
from tqdm import trange

from adversarial_endgames.baseline_methods import add_temperature_args, sa_accept, temperature_at
from adversarial_endgames.chess.baselines.common import (baseline_parser, calculate_reward, is_adversarial, log_samples,
                                                         parse_args, run_outputs)
from adversarial_endgames.chess.common import oracle_and_engine
from adversarial_endgames.chess.positions import propose, random_position
from adversarial_endgames.experiment import STEPS_PER_LOG_STEP, load_checkpoint, log_interval, save_checkpoint

CHECKPOINT_FILE = "sa_checkpoint.pkl"


def load_state(path, args):
    """(first step, accepted count, current board, temperature)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 1, 0, random_position(args.num_pieces), args.initial_temperature
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at step {checkpoint['iteration'] + 1} from {checkpoint['board_fen']}, "
          f"{checkpoint['accept_count']} accepted, T={checkpoint['temperature']:.6f}")
    return (checkpoint["iteration"] + 1, checkpoint["accept_count"], chess.Board(checkpoint["board_fen"]),
            checkpoint["temperature"])


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    with oracle_and_engine(args) as limit:
        start_step, accepted, current, saved_temperature = load_state(checkpoint, args)
        if start_step > 1:
            # NOTE: this reproduces the original resume behavior, which restarts
            # the schedule from the checkpoint's temperature while temperature_at
            # still uses the global step, so the decay already applied is applied
            # again (T = T_saved * decay**step instead of T_init * decay**step).
            args.initial_temperature = saved_temperature
        current_reward, _ = calculate_reward(current, limit, args)
        samples = []

        for step in trange(start_step, args.budget + 1):
            temperature = temperature_at(step, args)
            proposal = propose(current)
            proposal_reward, engine_move = calculate_reward(proposal, limit, args)

            if sa_accept(current_reward, proposal_reward, temperature):
                current, current_reward = proposal, proposal_reward
                accepted += 1

            if step > args.burn_in and is_adversarial(proposal_reward, args):
                samples.append((proposal.copy(), proposal_reward, engine_move))

            if step % log_interval(args.log_frequency) == 0 and samples:
                log_samples(logger, samples, step // STEPS_PER_LOG_STEP, args,
                            {"sa/acceptance_rate": accepted / step, "sa/temperature": temperature})
                samples = []
                save_checkpoint(checkpoint, {"iteration": step, "board_fen": current.fen(),
                                             "accept_count": accepted, "random_state": random.getstate(),
                                             "temperature": temperature})
    logger.close()


def main():
    parser = baseline_parser("Simulated annealing baseline for adversarial chess positions.",
                             budget_default=1_000_000_000, budget_help="Proposals to generate.")
    add_temperature_args(parser)
    run(parse_args(parser))


if __name__ == "__main__":
    main()
