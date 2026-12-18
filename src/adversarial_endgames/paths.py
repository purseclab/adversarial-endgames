"""Locations of external assets and of experiment outputs.

Outputs go under an output root (the repository root unless ADVEND_OUTPUT_ROOT
is set), in the layout the analysis code expects:

    <root>/tensorboard/<setting>/<run name>/   TensorBoard scalars
    <root>/fens_v2/<setting>/<run name>/       fens_<k>.csv: adversarial positions found
    <root>/checkpoints/<setting>/<run name>/   <method>_checkpoint.pkl
    <root>/density/<setting>/                  regular/adversarial_densities.csv

<setting> names the game, engine, node budget and piece count, e.g.
"Stockfish_us__move_n400_5" or "draughts_Scan_us__move_n400_5" (see
setting_name). These names are kept verbatim from the original experiments
so that existing results stay readable by the same scripts.

External assets default to the environment variables below, so a launcher can
configure them once instead of passing paths to every run:

    ADVEND_OUTPUT_ROOT      root for all outputs              (default: repository root)
    ADVEND_ENGINES_DIR      chess engine binaries, by name    (default: <repo>/engines)
    ADVEND_SYZYGY_PATH      chess Syzygy tablebases           (no default)
    ADVEND_DRAUGHTS_ROOT    draughts assets from scripts/setup/setup_draughts.sh (default: ~/draughts)
    ADVEND_DRAUGHTS_TABLEBASE  Kingsrow WLD directory, if not <draughts root>/kingsrow_wld/wld_database
    ADVEND_XIANGQI_ROOT     xiangqi assets from scripts/setup/setup_xiangqi.sh   (default: ~/xiangqi)
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")


def _env_dir(variable, default):
    return os.path.expanduser(os.environ.get(variable, default))


def output_root():
    return _env_dir("ADVEND_OUTPUT_ROOT", REPO_ROOT)


def output_dir(*parts, create=True):
    """Path under the output root, created unless create=False."""
    path = os.path.join(output_root(), *parts)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def engines_dir():
    return _env_dir("ADVEND_ENGINES_DIR", os.path.join(REPO_ROOT, "engines"))


def syzygy_path():
    """Default Syzygy directory, or None if ADVEND_SYZYGY_PATH is unset."""
    path = os.environ.get("ADVEND_SYZYGY_PATH")
    return os.path.expanduser(path) if path else None


def draughts_root():
    return _env_dir("ADVEND_DRAUGHTS_ROOT", "~/draughts")


def draughts_tablebase():
    default = os.path.join(draughts_root(), "kingsrow_wld", "wld_database")
    return _env_dir("ADVEND_DRAUGHTS_TABLEBASE", default)


def xiangqi_root():
    return _env_dir("ADVEND_XIANGQI_ROOT", "~/xiangqi")


def setting_name(engine, nodes, num_pieces, game=None):
    """Directory name shared by every run on one (game, engine, budget, pieces) setting.

    The "_us__move_" infix is historical (it marked the "uci separate"
    engine mode used by every run) and is kept so old and new runs line up.
    """
    prefix = f"{game}_" if game else ""
    return f"{prefix}{engine}_us__move_n{nodes}_{num_pieces}"
