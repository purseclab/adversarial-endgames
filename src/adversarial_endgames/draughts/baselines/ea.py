"""Evolutionary algorithm baseline for draughts (see adversarial_endgames.chess.baselines.ea).

Crossover, adapted from chess: draughts has no unique piece, but both sides
must keep pieces, so instead of placing the two kings first it places one
random piece of each color, each taken from a random parent. It then fills
squares from the shuffled union of both parents' (square, piece) pairs with
probability 1/2 each, up to the piece count. Parent men already respect the
promotion rows, so square-wise copying cannot create an illegal man. Invalid
offspring, or offspring with the wrong piece count, are replaced by a fresh
random position.

    python -m adversarial_endgames.draughts.baselines.ea --nodes 400 --num-pieces 5 --budget 2048000 --name my_run
"""

import random

from adversarial_endgames.baseline_methods import add_ea_args, tournament_select
from adversarial_endgames.draughts.baselines.common import (MIN_REWARD, baseline_parser, calculate_reward,
                                                            is_adversarial, log_samples, parse_args, run_outputs)
from adversarial_endgames.draughts.common import oracle_and_engine
from adversarial_endgames.draughts.positions import is_playable, propose, random_position
from adversarial_endgames.draughts.rules import build_fen, make_board, parse_fen
from adversarial_endgames.experiment import load_checkpoint, log_interval, save_checkpoint

CHECKPOINT_FILE = "ea_checkpoint.pkl"


def crossover(parent_a, parent_b, num_pieces):
    fen_a = parse_fen(parent_a.fen)
    fen_b = parse_fen(parent_b.fen)
    turn = random.choice([fen_a[0], fen_b[0]])
    child_white, child_black = {}, {}

    # parse_fen gives (turn, white, black): index 1 is white, 2 is black.
    for side_index, child_side in ((1, child_white), (2, child_black)):
        parent_side = random.choice([fen_a, fen_b])[side_index]
        if not parent_side:
            return random_position(num_pieces)
        square = random.choice(list(parent_side))
        child_side[square] = parent_side[square]

    candidates = []
    for side_index in (1, 2):
        for parent in (fen_a, fen_b):
            candidates.extend((side_index, square, is_king) for square, is_king in parent[side_index].items())
    random.shuffle(candidates)

    pieces_placed = len(child_white) + len(child_black)
    occupied = set(child_white) | set(child_black)
    for side_index, square, is_king in candidates:
        if pieces_placed >= num_pieces:
            break
        if square in occupied:
            continue
        if random.random() < 0.5:
            (child_white if side_index == 1 else child_black)[square] = is_king
            occupied.add(square)
            pieces_placed += 1

    # The step-1 pieces of the two colors can share a square, giving a FEN
    # with a white and a black piece on it; the oracle's reference path
    # handles those (see adversarial_endgames.draughts.tablebase.probe_wdl).
    child = make_board(build_fen(turn, child_white, child_black))
    if not is_playable(child) or pieces_placed != num_pieces:
        return random_position(num_pieces)
    return child


def load_state(path, args):
    """(queries used, generation, population, fitnesses, engine moves)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        population = [random_position(args.num_pieces) for _ in range(args.population_size)]
        return 0, 0, population, [MIN_REWARD] * args.population_size, [None] * args.population_size
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at generation {checkpoint['generation']}, query {checkpoint['i']}")
    population = [make_board(fen) for fen in checkpoint["population_fens"]]
    return (checkpoint["i"], checkpoint["generation"], population, checkpoint["fitnesses"],
            checkpoint["moves"])


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    interval = log_interval(args.log_frequency)

    with oracle_and_engine(args) as limit:
        queries, generation, population, fitnesses, moves = load_state(checkpoint, args)
        if generation == 0:
            for index, board in enumerate(population):
                fitnesses[index], moves[index] = calculate_reward(board, limit, args)
                queries += 1
        samples = []

        while queries < args.budget:
            intervals_before = queries // interval
            generation += 1

            elite = sorted(range(len(population)), key=lambda index: fitnesses[index],
                           reverse=True)[:args.elite_count]
            next_population = [population[index].copy() for index in elite]
            next_fitnesses = [fitnesses[index] for index in elite]
            next_moves = [moves[index] for index in elite]

            while len(next_population) < args.population_size:
                parent_a = tournament_select(population, fitnesses, args.tournament_size)
                parent_b = tournament_select(population, fitnesses, args.tournament_size)
                if random.random() < args.crossover_rate:
                    child = crossover(parent_a, parent_b, args.num_pieces)
                else:
                    child = random.choice([parent_a, parent_b]).copy()
                if random.random() < args.mutation_rate:
                    child = propose(child)

                child_reward, child_move = calculate_reward(child, limit, args)
                queries += 1
                next_population.append(child)
                next_fitnesses.append(child_reward)
                next_moves.append(child_move)

                if queries > args.burn_in and is_adversarial(child_reward, args) and child_move is not None:
                    samples.append((child.copy(), child_reward, child_move))

            population, fitnesses, moves = next_population, next_fitnesses, next_moves

            if queries // interval > intervals_before and samples:
                log_samples(logger, samples, (queries // interval) * args.log_frequency, args,
                            {"ea/generation": generation})
                samples = []
                # Engine moves are stored as their PDN strings.
                save_checkpoint(checkpoint, {
                    "i": queries, "generation": generation,
                    "population_fens": [board.fen for board in population], "fitnesses": fitnesses,
                    "moves": [move.pdn_move if hasattr(move, "pdn_move") else move for move in moves],
                    "random_state": random.getstate()})
    logger.close()


def main():
    parser = baseline_parser("Evolutionary algorithm baseline for adversarial draughts positions.",
                             budget_default=2_000_000, budget_help="Engine queries.")
    add_ea_args(parser)
    run(parse_args(parser))


if __name__ == "__main__":
    main()
