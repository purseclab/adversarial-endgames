"""Reward, logging and setup shared by the xiangqi baselines (see adversarial_endgames.chess.baselines.common).

Positions are FEN strings. One tablebase probe both validates a position
(illegal, uncovered or terminal positions get MIN_REWARD and cost no query)
and grades the engine's move.
"""

import argparse

from adversarial_endgames.experiment import add_reward_args, add_run_args, checkpoint_path
from adversarial_endgames.run_logger import RunLogger
from adversarial_endgames.xiangqi import tablebase
from adversarial_endgames.xiangqi.common import add_xiangqi_args, setting
from adversarial_endgames.xiangqi.positions import blunder_severity, move_label
from adversarial_endgames.xiangqi.rules import parse_fen

MIN_REWARD = 1e-5
# Material values for the balance bonus: conventional values, with the
# chariot playing the chess queen's 9, so the chess threshold of 5 allows the
# same moderate imbalance.
PIECE_VALUES = {"R": 9.0, "N": 4.0, "C": 4.5, "A": 2.0, "B": 2.0, "P": 1.0, "K": 0.0}
BALANCE_THRESHOLD = 5.0


def material_balance(pieces):
    return sum(PIECE_VALUES[p.upper()] if p.isupper() else -PIECE_VALUES[p.upper()] for p in pieces.values())


def calculate_reward(fen, nodes, args):
    """(reward, engine move); invalid positions return (MIN_REWARD, None) without an engine query."""
    _, pieces = parse_fen(fen)
    if len(pieces) > args.num_pieces:
        return MIN_REWARD, None
    root_wdl, children = tablebase.probe(fen)
    if not children:
        return MIN_REWARD, None
    balanced = 1.0 if abs(material_balance(pieces)) <= BALANCE_THRESHOLD else 0.0
    severity, engine_move = blunder_severity(fen, nodes, root_wdl, children)
    reward = args.base_reward + args.reward_balance * balanced + args.reward_fool * severity ** 2
    return max(reward, MIN_REWARD), engine_move


def query_used(reward, engine_move):
    """Whether a calculate_reward call counts toward the query budget (only early rejections are free)."""
    return not (reward == MIN_REWARD and engine_move is None)


def is_adversarial(reward, args):
    return reward >= args.reward_fool


def log_samples(logger, samples, log_step, args, extra_scalars):
    """Record (FEN, reward, engine move) samples found since the last write."""
    rows = [(fen, move_label(move)) for fen, _, move in samples]
    win_to_loss = sum(1 for _, reward, _ in samples if reward >= 4.0 * args.reward_fool)
    logger.log_adversarial(rows, log_step, args.log_frequency, num_win_to_loss=win_to_loss,
                           extra_scalars=extra_scalars)


def baseline_parser(description, budget_default, budget_help):
    parser = argparse.ArgumentParser(description=description)
    add_run_args(parser, budget_default, budget_help)
    add_xiangqi_args(parser)
    add_reward_args(parser)
    return parser


def parse_args(parser):
    args = parser.parse_args()
    print(args)
    return args


def run_outputs(args, checkpoint_file):
    """(RunLogger, checkpoint path) for this run."""
    run_setting = setting(args)
    return RunLogger(run_setting, args.name), checkpoint_path(run_setting, args.name, checkpoint_file)
