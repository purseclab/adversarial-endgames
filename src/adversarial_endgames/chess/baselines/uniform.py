"""Uniform-sampling baseline for chess, in two stages.

1. `sample` draws independent random positions, labels them with Syzygy and
   writes them to fens_v2/uniform_<pieces>/<sampler dir>/fens_<k>.csv, one
   file of --log-frequency * 1024 draws per k (k = start+20, start+40, ...):

     --sampler placements   num_pieces distinct (piece, square) slots out of the
                            12 x 64, uniformly; illegal and game-over positions
                            are dropped (the paper's uniform process). Dir "permmute".
     --sampler kings-first  one king per side plus random non-king pieces on
                            distinct squares, redrawn until legal. Dir "simple".

2. `evaluate` replays the placements samples against an engine and writes the
   positions where it blunders to fens_v2/<setting>/persimple/fens_<k>.csv,
   the same format as the search methods. Positions where the engine returns
   an illegal move are skipped here (unlike the reward of the other methods).

Directory names are historical ("permmute" is misspelled) and kept so earlier
results stay where the analysis expects them.

    python -m adversarial_endgames.chess.baselines.uniform sample --sampler placements --num-pieces 5 --stop 2000
    python -m adversarial_endgames.chess.baselines.uniform evaluate --engine Stockfish --nodes 400 --num-pieces 5
"""

import argparse
import csv
import os

import chess
import chess.engine
import torch

from adversarial_endgames import paths
from adversarial_endgames.chess import engine, tablebase
from adversarial_endgames.chess.common import add_chess_args, check_chess_args, setting
from adversarial_endgames.wdl import LOSS, outcome_class

SAMPLER_DIRS = {"placements": "permmute", "kings-first": "simple"}
EVALUATED_DIR = "persimple"
# Draws per output file = log_frequency * 1024; files are numbered in steps of log_frequency.
DRAWS_PER_LOG_STEP = 1024


def random_placement_position(num_pieces):
    """num_pieces distinct (piece, square) slots out of 768, uniformly (may be illegal)."""
    board = chess.Board(None)
    for slot in torch.randperm(768)[:num_pieces]:
        color = bool(slot // (64 * 6))  # slots 0-383 are black (chess.BLACK is False)
        piece_type = int((slot // 64) % 6) + 1
        board.set_piece_at(int(slot % 64), chess.Piece(piece_type, color))
    return board


def random_kings_first_position(num_pieces):
    """Kings on two random squares, other pieces random on the rest (may be illegal)."""
    squares = torch.randperm(64)[:num_pieces]
    board = chess.Board(None)
    board.set_piece_at(squares[-1], chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(squares[-2], chess.Piece(chess.KING, chess.BLACK))
    for index in range(num_pieces - 2):
        piece_type = torch.randint(chess.QUEEN, (1,)).item() + 1
        color = torch.randint(2, (1,)).item()
        board.set_piece_at(squares[index], chess.Piece(piece_type, color))
    return board


def draw_file(sampler, num_pieces, draws):
    """Labeled (fen, wdl) samples for one output file."""
    if sampler == "placements":
        boards = [random_placement_position(num_pieces) for _ in range(draws)]
        boards = [board for board in boards if board.is_valid() and not board.is_game_over()]
    else:
        boards = []
        for _ in range(draws):
            board = random_kings_first_position(num_pieces)
            while not board.is_valid():
                board = random_kings_first_position(num_pieces)
            boards.append(board)
    return [(board.fen(), tablebase.probe_wdl(board)) for board in boards]


def write_rows(rows, directory, filename):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, filename), "w") as f:
        for first, second in rows:
            f.write(f"{first}, {second}, \n")


def sample(args):
    directory = paths.output_dir("fens_v2", f"uniform_{args.num_pieces}", SAMPLER_DIRS[args.sampler])
    tablebase.open_tablebase(args.syzygy_path)
    try:
        log_step = args.start
        while log_step < args.stop:
            log_step += args.log_frequency
            rows = draw_file(args.sampler, args.num_pieces, args.log_frequency * DRAWS_PER_LOG_STEP)
            write_rows(rows, directory, f"fens_{log_step}.csv")
            print(f"Stored {len(rows)} samples for log step {log_step}")
    finally:
        tablebase.close_tablebase()


def batch_filenames(directory, batch, batch_size):
    """Sample files of batch number `batch` (fens_20.csv, fens_40.csv, ... in order)."""
    num_files = len(os.listdir(directory))
    batch_size = num_files if batch_size is None else batch_size
    first = batch * batch_size
    return [f"fens_{20 * (i + 1)}.csv" for i in range(first, min(first + batch_size, num_files))]


def engine_errors(path, limit):
    """(fen, engine move) for every sample in a file where the engine's legal move lowers the outcome class."""
    errors = []
    with open(path) as f:
        for line in csv.reader(f):
            if not line:
                continue
            fen, wdl_before = line[0], int(line[1])
            if wdl_before == LOSS:
                continue
            board = chess.Board(fen=fen)
            engine_move = engine.best_move(board, limit)
            if not board.is_legal(engine_move):
                continue
            board.push(engine_move)
            if outcome_class(wdl_before) == 0:
                wdl_before = -1
            wdl_after = -int(tablebase.probe_wdl_ab(board, alpha=-wdl_before))
            board.pop()
            if outcome_class(wdl_before) > outcome_class(wdl_after):
                errors.append((fen, engine_move.uci()))
    return errors


def evaluate(args):
    samples_dir = paths.output_dir("fens_v2", f"uniform_{args.num_pieces}", SAMPLER_DIRS["placements"],
                                   create=False)
    output = paths.output_dir("fens_v2", setting(args), EVALUATED_DIR)
    limit = chess.engine.Limit(nodes=args.nodes)
    tablebase.open_tablebase(args.syzygy_path)
    engine.open_engine(args.engine, args.engines_dir, clear_state=True)
    try:
        for filename in batch_filenames(samples_dir, args.batch, args.batch_size):
            path = os.path.join(samples_dir, filename)
            if not os.path.isfile(path):
                print(f"file {filename} not in {samples_dir}")
                continue
            print(f"Reading: {path}")
            write_rows(engine_errors(path, limit), output, filename)
    finally:
        engine.close_engine()
        tablebase.close_tablebase()


def main():
    parser = argparse.ArgumentParser(description="Uniform-sampling baseline for adversarial chess positions.")
    commands = parser.add_subparsers(dest="command", required=True)

    sample_parser = commands.add_parser("sample", help="Draw and label uniform random positions.")
    sample_parser.add_argument("--sampler", choices=list(SAMPLER_DIRS), default="placements")
    sample_parser.add_argument("--num-pieces", type=int, default=5)
    sample_parser.add_argument("--syzygy-path", type=str, default=paths.syzygy_path(),
                               help="Syzygy tablebase directory (default: $ADVEND_SYZYGY_PATH).")
    sample_parser.add_argument("--start", type=int, default=0,
                               help="Log step after which to start numbering files (to extend a sample).")
    sample_parser.add_argument("--stop", type=int, default=20000, help="Last log step to write.")
    sample_parser.add_argument("--log-frequency", type=int, default=20,
                               help="Log steps of 1024 draws per file.")

    evaluate_parser = commands.add_parser("evaluate", help="Find engine blunders among the placements samples.")
    evaluate_parser.add_argument("--num-pieces", type=int, default=5)
    evaluate_parser.add_argument("--nodes", type=int, default=400, help="Node budget of the engine under test.")
    evaluate_parser.add_argument("--batch", type=int, default=0,
                                 help="Which batch of --batch-size files to evaluate (for splitting across jobs).")
    evaluate_parser.add_argument("--batch-size", type=int, default=None,
                                 help="Files per batch (default: all files in one batch).")
    add_chess_args(evaluate_parser)

    args = parser.parse_args()
    if args.syzygy_path is None:
        parser.error("no Syzygy tablebases: pass --syzygy-path or set ADVEND_SYZYGY_PATH")
    print(args)
    if args.command == "sample":
        sample(args)
    else:
        check_chess_args(evaluate_parser, args)
        evaluate(args)


if __name__ == "__main__":
    main()
