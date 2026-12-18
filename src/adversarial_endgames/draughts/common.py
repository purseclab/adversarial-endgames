"""Draughts-specific CLI arguments and oracle/engine setup shared by all draughts entry points.

Asset defaults follow the layout of scripts/setup/setup_draughts.sh under
$ADVEND_DRAUGHTS_ROOT (default ~/draughts).
"""

import os
from contextlib import contextmanager

from draughts.engine import Limit

from adversarial_endgames import paths
from adversarial_endgames.draughts import engine, tablebase


def add_draughts_args(parser, cache_mb_default):
    root = paths.draughts_root()
    parser.add_argument("--engine-path", type=str, default=os.path.join(root, "scan31", "scan_31", "src", "scan"),
                        help="Hub-protocol engine binary (Scan 3.1).")
    parser.add_argument("--engine-cwd", type=str, default=os.path.join(root, "scan31", "scan_31"),
                        help="Engine working directory (Scan reads its data/ from there).")
    parser.add_argument("--probe-binary", type=str, default=os.path.join(paths.TOOLS_DIR, "egdb_probe"))
    parser.add_argument("--tablebase-path", type=str, default=paths.draughts_tablebase(),
                        help="Kingsrow WLD database directory (default: $ADVEND_DRAUGHTS_TABLEBASE, else "
                             "<draughts root>/kingsrow_wld/wld_database).")
    parser.add_argument("--tablebase-max-pieces", type=int, default=7,
                        help="Largest database slices to load.")
    parser.add_argument("--tablebase-cache-mb", type=int, default=cache_mb_default,
                        help="egdb_probe's resident cache; size it to the job's memory.")
    return parser


def setting(args):
    """Output directory name for this setting (see adversarial_endgames.paths)."""
    return paths.setting_name("Scan", args.nodes, args.num_pieces, game="draughts")


@contextmanager
def oracle_and_engine(args):
    """Start the database probe and the engine for the duration of a run; yields the search limit."""
    tablebase.open_tablebase(args.probe_binary, args.tablebase_path,
                             max_pieces=args.tablebase_max_pieces, cache_mb=args.tablebase_cache_mb)
    try:
        engine.open_engine(args.engine_path, engine_cwd=args.engine_cwd)
        try:
            yield Limit(nodes=args.nodes)
        finally:
            engine.close_engine()
    finally:
        tablebase.close_tablebase()
