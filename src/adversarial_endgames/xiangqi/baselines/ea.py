"""Evolutionary algorithm baseline for xiangqi (see adversarial_endgames.chess.baselines.ea).

Crossover follows chess: each side's king is placed where it stands in a
randomly chosen parent (the two palaces never overlap, so the kings cannot
collide). The child is then filled from the shuffled union of both parents'
non-king (square, piece) pairs with probability 1/2 each, up to the piece
count, skipping pieces that would exceed the per-side maxima. Invalid
offspring, or offspring with the wrong piece count, are replaced by a fresh
random position.

    python -m adversarial_endgames.xiangqi.baselines.ea --nodes 400 --num-pieces 5 --budget 2048000 --name my_run
"""

import random

from adversarial_endgames.baseline_methods import add_ea_args, tournament_select
from adversarial_endgames.experiment import load_checkpoint, log_interval, save_checkpoint
from adversarial_endgames.xiangqi.baselines.common import (MIN_REWARD, baseline_parser, calculate_reward,
                                                           is_adversarial, log_samples, parse_args, run_outputs)
from adversarial_endgames.xiangqi.common import oracle_and_engine
from adversarial_endgames.xiangqi.positions import PIECE_MAXIMA, is_playable, propose, random_position
from adversarial_endgames.xiangqi.rules import build_fen, parse_fen

CHECKPOINT_FILE = "ea_checkpoint.pkl"


def crossover(parent_a, parent_b, num_pieces):
    turn_a, pieces_a = parse_fen(parent_a)
    turn_b, pieces_b = parse_fen(parent_b)
    turn = random.choice([turn_a, turn_b])
    child = {}

    for king in ("K", "k"):
        parent = random.choice([pieces_a, pieces_b])
        child[next(sq for sq, piece in parent.items() if piece == king)] = king

    candidates = [(square, piece) for parent in (pieces_a, pieces_b)
                  for square, piece in parent.items() if piece.upper() != "K"]
    random.shuffle(candidates)

    pieces_placed = len(child)
    counts = {}
    for square, piece in candidates:
        if pieces_placed >= num_pieces:
            break
        if square in child:
            continue
        if counts.get(piece, 0) >= PIECE_MAXIMA[piece.upper()]:
            continue
        if random.random() < 0.5:
            child[square] = piece
            counts[piece] = counts.get(piece, 0) + 1
            pieces_placed += 1

    child_fen = build_fen(turn, child)
    if pieces_placed != num_pieces or not is_playable(child_fen):
        return random_position(num_pieces)
    return child_fen


def load_state(path, args):
    """(queries used, generation, population, fitnesses, engine moves)."""
    checkpoint = load_checkpoint(path, args.resume)
    if checkpoint is None:
        population = [random_position(args.num_pieces) for _ in range(args.population_size)]
        return 0, 0, population, [MIN_REWARD] * args.population_size, [None] * args.population_size
    random.setstate(checkpoint["random_state"])
    print(f"Resuming at generation {checkpoint['generation']}, query {checkpoint['i']}")
    return (checkpoint["i"], checkpoint["generation"], list(checkpoint["population_fens"]),
            checkpoint["fitnesses"], checkpoint["moves"])


def run(args):
    logger, checkpoint = run_outputs(args, CHECKPOINT_FILE)
    interval = log_interval(args.log_frequency)

    with oracle_and_engine(args) as nodes:
        queries, generation, population, fitnesses, moves = load_state(checkpoint, args)
        if generation == 0:
            for index, fen in enumerate(population):
                fitnesses[index], moves[index] = calculate_reward(fen, nodes, args)
                queries += 1
        samples = []

        while queries < args.budget:
            intervals_before = queries // interval
            generation += 1

            elite = sorted(range(len(population)), key=lambda index: fitnesses[index],
                           reverse=True)[:args.elite_count]
            next_population = [population[index] for index in elite]
            next_fitnesses = [fitnesses[index] for index in elite]
            next_moves = [moves[index] for index in elite]

            while len(next_population) < args.population_size:
                parent_a = tournament_select(population, fitnesses, args.tournament_size)
                parent_b = tournament_select(population, fitnesses, args.tournament_size)
                if random.random() < args.crossover_rate:
                    child = crossover(parent_a, parent_b, args.num_pieces)
                else:
                    child = random.choice([parent_a, parent_b])
                if random.random() < args.mutation_rate:
                    child = propose(child)

                child_reward, child_move = calculate_reward(child, nodes, args)
                queries += 1
                next_population.append(child)
                next_fitnesses.append(child_reward)
                next_moves.append(child_move)

                if queries > args.burn_in and is_adversarial(child_reward, args) and child_move is not None:
                    samples.append((child, child_reward, child_move))

            population, fitnesses, moves = next_population, next_fitnesses, next_moves

            if queries // interval > intervals_before and samples:
                log_samples(logger, samples, (queries // interval) * args.log_frequency, args,
                            {"ea/generation": generation})
                samples = []
                save_checkpoint(checkpoint, {"i": queries, "generation": generation,
                                             "population_fens": list(population), "fitnesses": fitnesses,
                                             "moves": moves, "random_state": random.getstate()})
    logger.close()


def main():
    parser = baseline_parser("Evolutionary algorithm baseline for adversarial xiangqi positions.",
                             budget_default=2_000_000, budget_help="Engine queries.")
    add_ea_args(parser)
    run(parse_args(parser))


if __name__ == "__main__":
    main()
