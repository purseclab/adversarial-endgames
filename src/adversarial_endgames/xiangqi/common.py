"""Xiangqi-specific CLI arguments and oracle/engine setup shared by all xiangqi entry points.

Asset defaults follow the layout of scripts/setup/setup_xiangqi.sh under
$ADVEND_XIANGQI_ROOT (default ~/xiangqi).
"""

import os
from contextlib import contextmanager

from adversarial_endgames import paths
from adversarial_endgames.xiangqi import engine, tablebase


def add_xiangqi_args(parser):
    root = paths.xiangqi_root()
    parser.add_argument("--engine-path", type=str, default=os.path.join(root, "Pikafish", "src", "pikafish"),
                        help="UCI xiangqi engine binary (Pikafish).")
    parser.add_argument("--probe-binary", type=str, default=os.path.join(paths.TOOLS_DIR, "xqtb_probe"))
    parser.add_argument("--tablebase-path", type=str, default=os.path.join(root, "EGTB_DTC"),
                        help="chessdb DTC tablebase directory.")
    parser.add_argument("--group-dat", type=str, default=os.path.join(paths.TOOLS_DIR, "xqtb", "GROUP.dat"),
                        help="Tablebase group index shipped with xqtb_probe.")
    parser.add_argument("--tablebase-cache-mb", type=int, default=4096,
                        help="xqtb_probe's resident cache; size it to the job's memory.")
    return parser


def setting(args):
    """Output directory name for this setting (see adversarial_endgames.paths)."""
    return paths.setting_name("Pikafish", args.nodes, args.num_pieces, game="xiangqi")


@contextmanager
def oracle_and_engine(args):
    """Start the tablebase probe and the engine for the duration of a run; yields the node limit."""
    tablebase.open_tablebase(args.probe_binary, args.tablebase_path, args.group_dat,
                             cache_mb=args.tablebase_cache_mb)
    try:
        engine.open_engine(args.engine_path)
        try:
            yield args.nodes
        finally:
            engine.close_engine()
    finally:
        tablebase.close_tablebase()
