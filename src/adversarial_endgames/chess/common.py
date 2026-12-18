"""Chess-specific CLI arguments and oracle/engine setup shared by all chess entry points."""

import argparse
import os
from contextlib import contextmanager

import chess.engine

from adversarial_endgames import paths
from adversarial_endgames.chess import engine, tablebase


def add_chess_args(parser, require_syzygy=True):
    parser.add_argument("--engine", type=str, required=True,
                        help="Engine under test: a binary name in --engines-dir, or a path.")
    parser.add_argument("--engines-dir", type=str, default=None,
                        help="Directory of engine binaries (default: $ADVEND_ENGINES_DIR or <repo>/engines).")
    parser.add_argument("--syzygy-path", type=str, default=paths.syzygy_path(),
                        help="Syzygy tablebase directory (default: $ADVEND_SYZYGY_PATH)." +
                             ("" if require_syzygy else " Optional here."))
    parser.add_argument("--clear-engine-state", default=True, action=argparse.BooleanOptionalAction,
                        help="Send ucinewgame before each search so positions are evaluated independently.")
    return parser


def check_chess_args(parser, args):
    if args.syzygy_path is None:
        parser.error("no Syzygy tablebases: pass --syzygy-path or set ADVEND_SYZYGY_PATH")


def setting(args, nodes=None):
    """Output directory name for this engine/budget/piece-count setting (see adversarial_endgames.paths)."""
    return paths.setting_name(os.path.basename(args.engine), args.nodes if nodes is None else nodes,
                              args.num_pieces)


@contextmanager
def oracle_and_engine(args):
    """Open the tablebase and engine for the duration of a run; yields the engine search limit."""
    tablebase.open_tablebase(args.syzygy_path)
    try:
        engine.open_engine(args.engine, args.engines_dir, clear_state=args.clear_engine_state)
        try:
            yield chess.engine.Limit(nodes=args.nodes)
        finally:
            engine.close_engine()
    finally:
        tablebase.close_tablebase()
