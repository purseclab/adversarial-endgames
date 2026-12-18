"""Reward, logging and setup shared by the chess baselines.

Every baseline scores positions with the same reward (see
adversarial_endgames.experiment.add_reward_args), so their adversarial-position curves are
comparable. Positions rejected before the engine is asked (illegal, game
over, too many pieces, wrong number of kings) get MIN_REWARD and cost no query.
"""

import argparse

import chess

from adversarial_endgames.chess.common import add_chess_args, check_chess_args, setting
from adversarial_endgames.chess.positions import blunder_severity, move_label
from adversarial_endgames.experiment import add_reward_args, add_run_args, checkpoint_path
from adversarial_endgames.run_logger import RunLogger

MIN_REWARD = 1e-5
# Material values for the balance bonus (king 0); |white - black| <= threshold earns it.
PIECE_VALUES = {chess.PAWN: 1.0, chess.KNIGHT: 2.7, chess.BISHOP: 3.2, chess.ROOK: 5.0, chess.QUEEN: 9.0}
BALANCE_THRESHOLD = 5


def material_balance(board):
    return sum(PIECE_VALUES.get(piece.piece_type, 0.0) * (1 if piece.color else -1)
               for piece in board.piece_map().values())


def calculate_reward(board, limit, args):
    """(reward, engine move); invalid positions return (MIN_REWARD, None) without an engine query."""
    if not board.is_valid() or board.is_game_over() or len(board.piece_map()) > args.num_pieces:
        return MIN_REWARD, None
    if len(board.pieces(chess.KING, chess.WHITE)) != 1 or len(board.pieces(chess.KING, chess.BLACK)) != 1:
        return MIN_REWARD, None

    balanced = 1.0 if abs(material_balance(board)) <= BALANCE_THRESHOLD else 0.0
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
    rows = [(board.fen(), move_label(move)) for board, _, move in samples]
    # severity 2 gives reward >= 4 * reward_fool: a win thrown into a loss.
    win_to_loss = sum(1 for _, reward, _ in samples if reward >= 4.0 * args.reward_fool)
    logger.log_adversarial(rows, log_step, args.log_frequency, num_win_to_loss=win_to_loss,
                           extra_scalars=extra_scalars)


def baseline_parser(description, budget_default, budget_help):
    parser = argparse.ArgumentParser(description=description)
    add_run_args(parser, budget_default, budget_help)
    add_chess_args(parser)
    add_reward_args(parser)
    return parser


def parse_args(parser):
    args = parser.parse_args()
    check_chess_args(parser, args)
    print(args)
    return args


def run_outputs(args, checkpoint_file):
    """(RunLogger, checkpoint path) for this run."""
    run_setting = setting(args)
    return RunLogger(run_setting, args.name), checkpoint_path(run_setting, args.name, checkpoint_file)
