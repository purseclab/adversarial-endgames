"""AS-LE without tablebases: engine mistakes are detected by a deeper search of the same engine.

The engine under test (the "player") picks a move at --player-nodes. An
oracle search scores every child position at --oracle-nodes (one search per
child, or a single MultiPV search with --multipv), and the scores are
bucketed into win / draw / loss with centipawn thresholds; scores between
buckets are ambiguous and ignored. The played move is flagged as a mistake
if its bucket is confidently known and some alternative's bucket is
confidently better. The search loop is AS-LE's (adversarial_endgames.chess.asle).

When Syzygy tables are available (--syzygy-path), each flag is also checked
against them and precision/recall are logged; they do not affect the search.
Outputs go to fens_no_tb/ and tensorboard/ under the setting
"<engine>_no_tb__p<player nodes>_o<oracle nodes>[_mpv]_<pieces>".
"""

import argparse
import os

import chess
import chess.engine
import chess.syzygy
from tqdm import trange

from adversarial_endgames.chess import engine as chess_engine
from adversarial_endgames.chess import tablebase
from adversarial_endgames.chess.asle import CHECKPOINT_FILE, MAX_FRONTIER, discovery_position, load_state, save_state
from adversarial_endgames.chess.common import add_chess_args
from adversarial_endgames.chess.positions import expand_neighbors, is_playable, move_label
from adversarial_endgames.experiment import (STEPS_PER_LOG_STEP, add_discovery_arg, add_run_args, checkpoint_path,
                                             log_interval)
from adversarial_endgames.run_logger import RunLogger
from adversarial_endgames.wdl import LOSS, outcome_class

MATE_SCORE = 100_000


def bucket(cp, args):
    """WDL bucket of a centipawn score (parent mover's perspective): 1, 0, -1, or None if ambiguous."""
    if cp >= args.centipawn_win:
        return 1
    if args.centipawn_draw_low <= cp <= args.centipawn_draw_high:
        return 0
    if cp <= args.centipawn_loss:
        return -1
    return None


def terminal_child_score(board):
    """Score of a game-over child position from the parent mover's perspective."""
    return MATE_SCORE if board.is_checkmate() else 0


def oracle_scores_per_move(engine, board, oracle_limit):
    """One oracle search per child position; scores from the parent mover's perspective."""
    scores = {}
    for move in board.legal_moves:
        board.push(move)
        if board.is_game_over():
            cp = terminal_child_score(board)
        else:
            info = engine.analyse(board, oracle_limit, game=object())
            cp = info["score"].pov(not board.turn).score(mate_score=MATE_SCORE)
        board.pop()
        scores[move] = cp
    return scores


def oracle_scores_multipv(engine, board, oracle_limit):
    """A single MultiPV root search covering all legal moves.

    The node budget is shared across all root moves, so --oracle-nodes is not
    directly comparable to the per-move mode at equal settings.
    """
    scores = {}
    infos = engine.analyse(board, oracle_limit, multipv=board.legal_moves.count(), game=object())
    for info in infos:
        if "pv" in info and "score" in info:
            scores[info["pv"][0]] = info["score"].pov(board.turn).score(mate_score=MATE_SCORE)
    return scores


def detect_mistake(engine, board, player_limit, oracle_limit, args):
    """(whether the player's move is flagged as a mistake, the move)."""
    engine_move = engine.play(board, player_limit, game=object()).move
    if engine_move is None:
        print(f"Engine returned no move for {board.fen()}")
        return False, None
    if not board.is_legal(engine_move):
        return True, engine_move

    if args.multipv:
        scores = oracle_scores_multipv(engine, board, oracle_limit)
    else:
        scores = oracle_scores_per_move(engine, board, oracle_limit)

    if engine_move not in scores:
        return False, engine_move
    played_bucket = bucket(scores[engine_move], args)
    if played_bucket is None or played_bucket == 1:
        return False, engine_move
    for move, cp in scores.items():
        if move == engine_move:
            continue
        alternative_bucket = bucket(cp, args)
        if alternative_bucket is not None and alternative_bucket > played_bucket:
            return True, engine_move
    return False, engine_move


def tablebase_mistake(board, move):
    """Ground truth for the played move (as in positions.blunder_severity): True/False, or None if unprobeable."""
    try:
        wdl_before = int(tablebase.probe_wdl(board))
    except (chess.syzygy.MissingTableError, KeyError):
        return None
    if wdl_before == LOSS:
        return False
    if move is None or not board.is_legal(move):
        return True
    if outcome_class(wdl_before) == 0:
        wdl_before = -1
    board.push(move)
    try:
        wdl_after = -int(tablebase.probe_wdl_ab(board, alpha=-wdl_before))
    except (chess.syzygy.MissingTableError, KeyError):
        return None
    finally:
        board.pop()
    return outcome_class(wdl_before) - outcome_class(wdl_after) > 0


def log_interval_results(logger, flagged, confusion, log_step, args):
    """Write flagged positions and, when validating, the detector's confusion counts vs Syzygy."""
    steps = log_interval(args.log_frequency)
    logger.save_fens(flagged, log_step)
    logger.scalar("val/flagged_percent", 100.0 * len(flagged) / steps, log_step)

    tp, fp, fn, tn = confusion
    labeled = tp + fp + fn + tn
    if labeled > 0:
        logger.scalar("val/error_percent", 100.0 * (tp + fn) / labeled, log_step)
        logger.scalar("val/true_positives", tp, log_step)
        logger.scalar("val/false_positives", fp, log_step)
        logger.scalar("val/false_negatives", fn, log_step)
        if tp + fp > 0:
            logger.scalar("val/precision", tp / (tp + fp), log_step)
        if tp + fn > 0:
            logger.scalar("val/recall", tp / (tp + fn), log_step)
    print(f"log step {log_step}: flagged {100.0 * len(flagged) / steps:.2f}% TP {tp} FP {fp} FN {fn} TN {tn}")


def run(args):
    validate = args.validate and args.syzygy_path is not None
    if args.validate and not validate:
        print("No Syzygy path given; running without validation.")
    if validate:
        try:
            tablebase.open_tablebase(args.syzygy_path)
        except (FileNotFoundError, OSError) as e:
            print(f"Could not open tablebases at {args.syzygy_path} ({e}); running without validation.")
            validate = False

    oracle_nodes = args.oracle_nodes if args.oracle_nodes is not None else args.player_nodes
    multipv_suffix = "_mpv" if args.multipv else ""
    run_setting = (f"{os.path.basename(args.engine)}_no_tb__p{args.player_nodes}_o{oracle_nodes}"
                   f"{multipv_suffix}_{args.num_pieces}")
    checkpoint = checkpoint_path(run_setting, args.name, CHECKPOINT_FILE)
    try:
        start_step, current = load_state(checkpoint, args)
        engine = chess_engine.open_engine(args.engine, args.engines_dir, clear_state=True)
    except BaseException:
        tablebase.close_tablebase()
        raise
    logger = RunLogger(run_setting, args.name, fens_dir="fens_no_tb")
    player_limit = chess.engine.Limit(nodes=args.player_nodes)
    oracle_limit = chess.engine.Limit(nodes=oracle_nodes)

    try:
        flagged = []
        confusion = [0, 0, 0, 0]  # TP, FP, FN, TN against Syzygy, per results interval
        frontier = []
        visited = set()

        for step in trange(start_step, args.budget + 1):
            candidate = None
            while frontier and candidate is None:
                position = frontier.pop()
                if position.fen() not in visited:
                    candidate = position

            if len(frontier) > MAX_FRONTIER:
                frontier = frontier[::2]

            if candidate is None:
                visited.clear()
                candidate = discovery_position(current, args.num_pieces, args.discovery)

            current = candidate
            assert is_playable(current)
            visited.add(current.fen())
            is_flagged, engine_move = detect_mistake(engine, current, player_limit, oracle_limit, args)

            if validate:
                truth = tablebase_mistake(current, engine_move)
                if truth is not None:
                    if is_flagged:
                        confusion[0 if truth else 1] += 1
                    else:
                        confusion[2 if truth else 3] += 1

            if step > args.burn_in and is_flagged:
                flagged.append((current.fen(), move_label(engine_move)))
                expand_neighbors(current, frontier)

            if step % log_interval(args.log_frequency) == 0:
                log_interval_results(logger, flagged, confusion, step // STEPS_PER_LOG_STEP, args)
                flagged = []
                confusion = [0, 0, 0, 0]
                save_state(checkpoint, step, current, args.discovery)
    finally:
        logger.close()
        chess_engine.close_engine()
        tablebase.close_tablebase()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_run_args(parser, budget_default=1_000_000_000, budget_help="Positions to evaluate.",
                 nodes_default=None)
    add_chess_args(parser, require_syzygy=False)
    add_discovery_arg(parser)
    parser.add_argument("--player-nodes", type=int, required=True,
                        help="Node budget of the move-picking search (the engine under test).")
    parser.add_argument("--oracle-nodes", type=int, default=None,
                        help="Node budget of the child-scoring searches (default: --player-nodes).")
    parser.add_argument("--multipv", default=False, action=argparse.BooleanOptionalAction,
                        help="Score root moves with one MultiPV search instead of one search per child.")
    # Threshold defaults come from a sweep against Syzygy on 5-piece positions
    # (Stockfish, 400-node player): moderate win/loss bounds with a wide draw
    # band beat tighter and wider settings at both oracle budgets. They assume
    # Stockfish's normalized eval (100 cp ~ 50% win probability).
    parser.add_argument("--centipawn-win", type=int, default=150,
                        help="Scores at or above this are winning.")
    parser.add_argument("--centipawn-draw-low", type=int, default=-100,
                        help="Lower bound (inclusive) of the draw bucket.")
    parser.add_argument("--centipawn-draw-high", type=int, default=100,
                        help="Upper bound (inclusive) of the draw bucket.")
    parser.add_argument("--centipawn-loss", type=int, default=-150,
                        help="Scores at or below this are losing.")
    parser.add_argument("--validate", default=True, action=argparse.BooleanOptionalAction,
                        help="Log the detector's precision/recall against Syzygy (needs --syzygy-path).")
    args = parser.parse_args()
    print(args)
    run(args)


if __name__ == "__main__":
    main()
