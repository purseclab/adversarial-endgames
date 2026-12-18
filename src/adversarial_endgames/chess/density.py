"""Neighbor-density measurement for chess (see adversarial_endgames.neighbor_density).

    python -m adversarial_endgames.chess.density --engine Stockfish --nodes 400 --num-pieces 5 --max-points 1000
"""

import argparse
import random

from adversarial_endgames import neighbor_density
from adversarial_endgames.chess.common import add_chess_args, check_chess_args, oracle_and_engine, setting
from adversarial_endgames.chess.positions import engine_is_fooled, is_playable, random_position, relocation_neighbors


def fooled_if_playable(board, limit):
    if not is_playable(board):
        return False, None
    return engine_is_fooled(board, limit)


def adversarial_neighbor_percent(board, limit, max_neighbors):
    """Percentage of (up to max_neighbors random) relocation neighbors that fool the engine."""
    neighbors = relocation_neighbors(board)
    random.shuffle(neighbors)
    neighbors = neighbors[:max_neighbors]
    fooling = sum(1 for neighbor in neighbors if fooled_if_playable(neighbor, limit)[0])
    return 100.0 * fooling / len(neighbors)


def sample_point(num_pieces, adversarial, limit, max_neighbors):
    """A random playable position that is (or is not) adversarial, with its neighbor density."""
    board = random_position(num_pieces)
    fooled, engine_move = fooled_if_playable(board, limit)
    while not is_playable(board) or fooled != adversarial:
        board = random_position(num_pieces)
        fooled, engine_move = fooled_if_playable(board, limit)
    return board.fen(), engine_move, adversarial_neighbor_percent(board, limit, max_neighbors)


def main():
    parser = argparse.ArgumentParser(description="Neighbor density of regular vs adversarial chess positions.")
    neighbor_density.add_density_args(parser)
    add_chess_args(parser)
    args = parser.parse_args()
    check_chess_args(parser, args)
    print(args)
    with oracle_and_engine(args) as limit:
        neighbor_density.measure(
            setting(args), args.max_points, args.resume,
            lambda adversarial: sample_point(args.num_pieces, adversarial, limit, args.neighbors_per_point))


if __name__ == "__main__":
    main()
