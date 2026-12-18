"""Neighbor-density measurement for international draughts (see adversarial_endgames.neighbor_density).

    python -m adversarial_endgames.draughts.density --nodes 400 --num-pieces 5 --max-points 1000
"""

import argparse
import random

from adversarial_endgames import neighbor_density
from adversarial_endgames.draughts.common import add_draughts_args, oracle_and_engine, setting
from adversarial_endgames.draughts.positions import engine_is_fooled, is_playable, random_position, relocation_neighbors


def adversarial_neighbor_percent(board, limit, max_neighbors):
    neighbors = relocation_neighbors(board)
    random.shuffle(neighbors)
    neighbors = neighbors[:max_neighbors]
    fooling = sum(1 for neighbor in neighbors if engine_is_fooled(neighbor, limit)[0])
    return 100.0 * fooling / len(neighbors)


def sample_point(num_pieces, adversarial, limit, max_neighbors):
    board = random_position(num_pieces)
    fooled, engine_move = engine_is_fooled(board, limit)
    while not is_playable(board) or fooled != adversarial:
        board = random_position(num_pieces)
        fooled, engine_move = engine_is_fooled(board, limit)
    move = engine_move.pdn_move if hasattr(engine_move, "pdn_move") else str(engine_move)
    return board.fen, move, adversarial_neighbor_percent(board, limit, max_neighbors)


def main():
    parser = argparse.ArgumentParser(description="Neighbor density of regular vs adversarial draughts positions.")
    neighbor_density.add_density_args(parser)
    add_draughts_args(parser, cache_mb_default=32768)
    args = parser.parse_args()
    print(args)
    with oracle_and_engine(args) as limit:
        neighbor_density.measure(
            setting(args), args.max_points, args.resume,
            lambda adversarial: sample_point(args.num_pieces, adversarial, limit, args.neighbors_per_point))


if __name__ == "__main__":
    main()
