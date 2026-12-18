"""Random-restart hill climbing baseline for chess.

--mode stochastic (default): each step scores one random proposal and moves
    to it if its reward is >= the current one (>= lets the climb drift across
    the plateau of equally rewarded positions). 1 query per step.
--mode steepest: each step scores the whole neighborhood
    (positions.all_neighbors, ~150-300 legal positions at 5-6 pieces) and
    moves to the best if it is >= the current one.

After --patience consecutive steps without a strict improvement the climb
restarts from a fresh random position. The budget counts engine queries, so
both modes sit on the same x-axis as every other method.

Unlike AS-LE, a restart discards everything learned about the current
cluster; the gap between the two measures the value of exhausting clusters.
"""

import random

import chess
from tqdm import tqdm

from adversarial_endgames.baseline_methods import add_rrhc_args
from adversarial_endgames.chess.baselines.common import (baseline_parser, calculate_reward, is_adversarial, log_samples,
                                                         parse_args, query_used, run_outputs)
from adversarial_endgames.chess.common import oracle_and_engine
from adversarial_endgames.chess.positions import all_neighbors, propose, random_position
from adversarial_endgames.experiment import STEPS_PER_LOG_STEP, load_checkpoint, log_interval, save_checkpoint

CHECKPOINT_FILE = "rrhc_checkpoint.pkl"


def stochastic_step(current, current_reward, limit, args):
    """(next board, its reward, engine move, queries used, strictly improved)."""
    proposal = propose(current)
    proposal_reward, engine_move = calculate_reward(proposal, limit, args)
    queries = 1 if query_used(proposal_reward, engine_move) else 0
    if proposal_reward >= current_reward:
        return proposal, proposal_reward, engine_move, queries, proposal_reward > current_reward
    return current, current_reward, None, queries, False


def steepest_step(current, current_reward, limit, args):
    """(best neighbor if >= current else current, its reward, engine move, queries used, strictly improved)."""
    best, best_reward, best_move = current, current_reward, None
    queries = 0
    for neighbor in all_neighbors(current):
        reward, engine_move = calculate_reward(neighbor, limit, args)
        if query_used(reward, engine_move):
            queries += 1
        if reward >= best_reward:
            best, best_reward, best_move = neighbor, reward, engine_move
    return best, best_reward, best_move, queries, best_reward > current_reward


def load_state(path, args):
    """(queries used, current board, restarts, steps without improvement)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 0, random_position(args.num_pieces), 0, 0
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at query {checkpoint['i']} from {checkpoint['board_fen']}, "
          f"{checkpoint['restarts']} restarts")
    return (checkpoint["i"], chess.Board(checkpoint["board_fen"]), checkpoint["restarts"],
            checkpoint["no_improve_steps"])


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    take_step = stochastic_step if args.mode == "stochastic" else steepest_step
    interval = log_interval(args.log_frequency)

    with oracle_and_engine(args) as limit:
        queries, current, restarts, steps_without_improvement = load_state(checkpoint, args)
        current_reward, _ = calculate_reward(current, limit, args)
        samples = []
        progress = tqdm(total=args.budget, initial=queries, unit="queries")

        while queries < args.budget:
            intervals_before = queries // interval
            new, new_reward, engine_move, used, improved = take_step(current, current_reward, limit, args)
            queries += used
            progress.update(used)

            if new_reward >= current_reward:
                current, current_reward = new, new_reward
            steps_without_improvement = 0 if improved else steps_without_improvement + 1

            if queries > args.burn_in and is_adversarial(new_reward, args) and engine_move is not None:
                samples.append((new.copy(), new_reward, engine_move))

            if steps_without_improvement >= args.patience:
                current = random_position(args.num_pieces)
                current_reward, _ = calculate_reward(current, limit, args)
                queries += 1
                progress.update(1)
                restarts += 1
                steps_without_improvement = 0

            # Stochastic mode writes when the query count lands exactly on an
            # interval boundary. A steepest sweep jumps over boundaries, so it
            # writes after the sweep that crosses one, labeled with that boundary.
            if args.mode == "stochastic":
                write = queries % interval == 0
                log_step = queries // STEPS_PER_LOG_STEP
            else:
                write = queries // interval > intervals_before
                log_step = (queries // interval) * args.log_frequency
            if write and samples:
                log_samples(logger, samples, log_step, args, {"rrhc/restarts": restarts})
                samples = []
                save_checkpoint(checkpoint, {"i": queries, "board_fen": current.fen(), "restarts": restarts,
                                             "no_improve_steps": steps_without_improvement,
                                             "random_state": random.getstate()})
        progress.close()
    logger.close()


def main():
    parser = baseline_parser("Random-restart hill climbing baseline for adversarial chess positions.",
                             budget_default=2_000_000, budget_help="Engine queries.")
    add_rrhc_args(parser, steepest_sweep_size="~150-300")
    run(parse_args(parser))


if __name__ == "__main__":
    main()
