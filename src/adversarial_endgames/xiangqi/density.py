"""Neighbor-density measurement for xiangqi (see adversarial_endgames.neighbor_density).

    python -m adversarial_endgames.xiangqi.density --nodes 400 --num-pieces 5 --max-points 1000
"""

import argparse
import random

from adversarial_endgames import neighbor_density
from adversarial_endgames.xiangqi.common import add_xiangqi_args, oracle_and_engine, setting
from adversarial_endgames.xiangqi.positions import engine_is_fooled, is_playable, random_position, relocation_neighbors


def adversarial_neighbor_percent(fen, nodes, max_neighbors):
    neighbors = relocation_neighbors(fen)
    random.shuffle(neighbors)
    neighbors = neighbors[:max_neighbors]
    fooling = sum(1 for neighbor in neighbors if engine_is_fooled(neighbor, nodes)[0])
    return 100.0 * fooling / len(neighbors)


def sample_point(num_pieces, adversarial, nodes, max_neighbors):
    fen = random_position(num_pieces)
    fooled, engine_move = engine_is_fooled(fen, nodes)
    while not is_playable(fen) or fooled != adversarial:
        fen = random_position(num_pieces)
        fooled, engine_move = engine_is_fooled(fen, nodes)
    return fen, str(engine_move), adversarial_neighbor_percent(fen, nodes, max_neighbors)


def main():
    parser = argparse.ArgumentParser(description="Neighbor density of regular vs adversarial xiangqi positions.")
    neighbor_density.add_density_args(parser)
    add_xiangqi_args(parser)
    args = parser.parse_args()
    print(args)
    with oracle_and_engine(args) as nodes:
        neighbor_density.measure(
            setting(args), args.max_points, args.resume,
            lambda adversarial: sample_point(args.num_pieces, adversarial, nodes, args.neighbors_per_point))


if __name__ == "__main__":
    main()
