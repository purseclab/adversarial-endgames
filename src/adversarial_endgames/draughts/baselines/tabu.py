"""Tabu search baseline for draughts (see adversarial_endgames.chess.baselines.tabu).

The tabu list keys on the full FEN (side to move included). A steepest step
scores the whole neighborhood (~700-1200 positions). The budget counts
engine queries.

    python -m adversarial_endgames.draughts.baselines.tabu --mode steepest --nodes 400 --num-pieces 5 --budget 2048000
"""

import random

from tqdm import tqdm

from adversarial_endgames.baseline_methods import add_tabu_args
from adversarial_endgames.draughts.baselines.common import (baseline_parser, calculate_reward, is_adversarial,
                                                            log_samples, parse_args, query_used, run_outputs)
from adversarial_endgames.draughts.common import oracle_and_engine
from adversarial_endgames.draughts.positions import all_neighbors, propose, random_position
from adversarial_endgames.draughts.rules import make_board
from adversarial_endgames.experiment import load_checkpoint, log_interval, save_checkpoint
from adversarial_endgames.tabu_list import TabuList

CHECKPOINT_FILE = "ts_checkpoint.pkl"


def tabu_key(board):
    return board.fen


def best_admissible(candidates, tabu, best_reward_so_far, limit, args):
    """Score all candidates: (chosen board, its reward, engine move, queries used).

    The board is None only if there were no candidates.
    """
    admissible = (None, -1.0, None)
    tabu_fallback = (None, -1.0, None)
    queries = 0
    for candidate in candidates:
        reward, engine_move = calculate_reward(candidate, limit, args)
        if query_used(reward, engine_move):
            queries += 1
        if not tabu.is_tabu(candidate) or reward > best_reward_so_far:
            if reward > admissible[1]:
                admissible = (candidate, reward, engine_move)
        elif reward > tabu_fallback[1]:
            tabu_fallback = (candidate, reward, engine_move)
    chosen = admissible if admissible[0] is not None else tabu_fallback
    return (*chosen, queries)


def candidates_for(board, args):
    if args.mode == "steepest":
        return all_neighbors(board)
    return [propose(board) for _ in range(args.candidates)]


def load_state(path, args):
    """(queries used, current board, best reward so far, tabu hits, tabu list)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        return 0, random_position(args.num_pieces), -1.0, 0, TabuList(args.tabu_tenure, tabu_key)
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at query {checkpoint['i']} from {checkpoint['board_fen']}, "
          f"best reward {checkpoint['best_reward']:.4f}, {checkpoint['tabu_hits']} tabu hits")
    return (checkpoint["i"], make_board(checkpoint["board_fen"]), checkpoint["best_reward"],
            checkpoint["tabu_hits"], TabuList.from_checkpoint(args.tabu_tenure, tabu_key, checkpoint))


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    interval = log_interval(args.log_frequency)

    with oracle_and_engine(args) as limit:
        queries, current, best_reward_so_far, tabu_hits, tabu = load_state(checkpoint, args)
        current_reward, _ = calculate_reward(current, limit, args)
        tabu.add(current)
        samples = []
        progress = tqdm(total=args.budget, initial=queries, unit="queries")

        def write_results(log_step):
            log_samples(logger, samples, log_step, args, {"ts/tabu_hits": tabu_hits})
            save_checkpoint(checkpoint, {"i": queries, "board_fen": current.fen, "best_reward": best_reward_so_far,
                                         "tabu_hits": tabu_hits, **tabu.checkpoint_state(),
                                         "random_state": random.getstate()})

        while queries < args.budget:
            intervals_before = queries // interval
            new, new_reward, engine_move, used = best_admissible(
                candidates_for(current, args), tabu, best_reward_so_far, limit, args)
            queries += used
            progress.update(used)

            if new is None:
                # No candidates at all (degenerate position): start over.
                current = random_position(args.num_pieces)
                current_reward, _ = calculate_reward(current, limit, args)
                tabu = TabuList(args.tabu_tenure, tabu_key)
                tabu.add(current)
                queries += 1
                progress.update(1)
                continue

            # A "tabu hit": the move was only possible via aspiration, or every
            # better candidate was tabu.
            if tabu.is_tabu(new) or new_reward < current_reward:
                tabu_hits += 1

            tabu.add(new)
            current, current_reward = new, new_reward
            best_reward_so_far = max(best_reward_so_far, new_reward)

            if queries > args.burn_in and is_adversarial(new_reward, args) and engine_move is not None:
                samples.append((new.copy(), new_reward, engine_move))

            # Write after the step that crosses an interval boundary, labeled with that boundary.
            if queries // interval > intervals_before and samples:
                write_results((queries // interval) * args.log_frequency)
                samples = []
        progress.close()
    logger.close()


def main():
    parser = baseline_parser("Tabu search baseline for adversarial draughts positions.",
                             budget_default=2_000_000, budget_help="Engine queries.")
    add_tabu_args(parser, steepest_sweep_size="~700-1200", default_candidates=32)
    run(parse_args(parser))


if __name__ == "__main__":
    main()
