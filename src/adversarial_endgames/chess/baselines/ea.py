"""Evolutionary algorithm baseline for chess.

A generational genetic algorithm over a population of positions:
  - elitism: the --elite-count fittest individuals survive unchanged;
  - tournament selection of two parents;
  - with probability --crossover-rate, square-wise crossover (below), else
    a copy of one parent;
  - with probability --mutation-rate, mutation by the shared proposal kernel
    (positions.propose), so mutation is no stronger than the other methods' moves.

Fitness is the shared reward, one engine query per offspring; the budget
counts engine queries.

Crossover: each side's king comes from a random parent (moved to a random
free square if the squares collide), then every non-king piece of either
parent is considered in random order and placed with probability 1/2 until
the piece count is reached. Invalid offspring are replaced by a fresh random
position rather than repaired.
"""

import random

import chess

from adversarial_endgames.baseline_methods import add_ea_args, tournament_select
from adversarial_endgames.chess.baselines.common import (MIN_REWARD, baseline_parser, calculate_reward, is_adversarial,
                                                         log_samples, parse_args, run_outputs)
from adversarial_endgames.chess.common import oracle_and_engine
from adversarial_endgames.chess.positions import propose, random_position
from adversarial_endgames.experiment import load_checkpoint, log_interval, save_checkpoint

CHECKPOINT_FILE = "ea_checkpoint.pkl"


def crossover(parent_a, parent_b, num_pieces):
    child = chess.Board(None)

    for color in [chess.WHITE, chess.BLACK]:
        parent = random.choice([parent_a, parent_b])
        king_squares = list(parent.pieces(chess.KING, color))
        if not king_squares:
            return random_position(num_pieces)
        king_square = king_squares[0]
        if child.piece_at(king_square) is not None:
            free = [sq for sq in chess.SQUARES if child.piece_at(sq) is None]
            if not free:
                return random_position(num_pieces)
            king_square = random.choice(free)
        child.set_piece_at(king_square, chess.Piece(chess.KING, color))

    candidates = []
    for square in chess.SQUARES:
        for parent in (parent_a, parent_b):
            piece = parent.piece_at(square)
            if piece is not None and piece.piece_type != chess.KING:
                candidates.append((square, piece))
    random.shuffle(candidates)

    pieces_placed = len(child.piece_map())
    for square, piece in candidates:
        if pieces_placed >= num_pieces:
            break
        if child.piece_at(square) is not None:
            continue
        if random.random() < 0.5:
            child.set_piece_at(square, piece)
            pieces_placed += 1

    if not child.is_valid() or child.is_game_over() or len(child.piece_map()) != num_pieces:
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
    population = [chess.Board(fen) for fen in checkpoint["population_fens"]]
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
            next_population = [population[index].copy(stack=False) for index in elite]
            next_fitnesses = [fitnesses[index] for index in elite]
            next_moves = [moves[index] for index in elite]

            while len(next_population) < args.population_size:
                parent_a = tournament_select(population, fitnesses, args.tournament_size)
                parent_b = tournament_select(population, fitnesses, args.tournament_size)
                if random.random() < args.crossover_rate:
                    child = crossover(parent_a, parent_b, args.num_pieces)
                else:
                    child = random.choice([parent_a, parent_b]).copy(stack=False)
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
                save_checkpoint(checkpoint, {"i": queries, "generation": generation,
                                             "population_fens": [board.fen() for board in population],
                                             "fitnesses": fitnesses, "moves": moves,
                                             "random_state": random.getstate()})
    logger.close()


def main():
    parser = baseline_parser("Evolutionary algorithm baseline for adversarial chess positions.",
                             budget_default=2_000_000, budget_help="Engine queries.")
    add_ea_args(parser)
    run(parse_args(parser))


if __name__ == "__main__":
    main()
