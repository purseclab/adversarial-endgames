"""Reward, logging and setup shared by the draughts baselines (see adversarial_endgames.chess.baselines.common).

Positions rejected before the engine is asked (too many pieces, a side
without pieces, game over) get MIN_REWARD and cost no query.
"""

import argparse

from adversarial_endgames.draughts.common import add_draughts_args, setting
from adversarial_endgames.draughts.positions import blunder_severity, is_playable, move_label
from adversarial_endgames.draughts.rules import parse_fen
from adversarial_endgames.experiment import add_reward_args, add_run_args, checkpoint_path
from adversarial_endgames.run_logger import RunLogger

MIN_REWARD = 1e-5
# Material values for the balance bonus. A king is worth about three men;
# |white - black| <= 3 plays the role of the chess threshold of 5.
MAN_VALUE = 1.0
KING_VALUE = 3.0
BALANCE_THRESHOLD = 3.0


def material(side):
    return sum(KING_VALUE if is_king else MAN_VALUE for is_king in side.values())


def calculate_reward(board, limit, args):
    """(reward, engine move); invalid positions return (MIN_REWARD, None) without an engine query."""
    _, white, black = parse_fen(board.fen)
    if len(white) + len(black) > args.num_pieces or not is_playable(board):
        return MIN_REWARD, None
    balanced = 1.0 if abs(material(white) - material(black)) <= BALANCE_THRESHOLD else 0.0
    severity, engine_move = blunder_severity(board, limit)
    reward = args.base_reward + args.reward_balance * balanced + args.reward_fool * severity ** 2
    return max(reward, MIN_REWARD), engine_move


def query_used(reward, engine_move):
    """Whether a calculate_reward call counts toward the query budget (only early rejections are free)."""
    return not (reward == MIN_REWARD and engine_move is None)


def is_adversarial(reward, args):
    return reward >= args.reward_fool


def log_samples(logger, samples, log_step, args, extra_scalars):
    """Record (board, reward, engine move) samples found since the last write."""
    rows = [(board.fen, move_label(move)) for board, _, move in samples]
    win_to_loss = sum(1 for _, reward, _ in samples if reward >= 4.0 * args.reward_fool)
    logger.log_adversarial(rows, log_step, args.log_frequency, num_win_to_loss=win_to_loss,
                           extra_scalars=extra_scalars)


def baseline_parser(description, budget_default, budget_help):
    parser = argparse.ArgumentParser(description=description)
    add_run_args(parser, budget_default, budget_help)
    add_draughts_args(parser, cache_mb_default=4096)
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
