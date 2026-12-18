"""The chess engine under test, driven over UCI by python-chess.

Engines are given by name, resolved against the engines directory
(ADVEND_ENGINES_DIR, default <repo>/engines), or as a path. One engine process
is shared per process.
"""

import os

import chess.engine

from adversarial_endgames import paths

_engine = None
_clear_state = False


def engine_path(name, engines_dir=None):
    """Binary for an engine name (an absolute path is returned unchanged)."""
    return os.path.join(engines_dir or paths.engines_dir(), name)


def open_engine(name, engines_dir=None, clear_state=True):
    """Start the engine once per process and return it.

    clear_state: send ucinewgame before every search (python-chess does so
        whenever the `game` argument changes), so no hash-table or history
        state leaks between unrelated positions; the hash is also shrunk to
        1 MB since it is cleared anyway. Lc0 takes no Hash option.
    """
    global _engine, _clear_state
    if _engine is None:
        print(f"Loading {name}")
        _engine = chess.engine.SimpleEngine.popen_uci(engine_path(name, engines_dir))
        _clear_state = clear_state
        if clear_state and "lc0" not in name.lower():
            _engine.configure({"Hash": 1})
    return _engine


def close_engine():
    global _engine
    if _engine is not None:
        _engine.quit()
        _engine = None


def best_move(board, limit):
    """The engine's move in this position, or None if the search failed."""
    try:
        if _clear_state:
            return _engine.play(board, limit, game=object()).move
        return _engine.play(board, limit).move
    except Exception as e:
        print(e)
        return None
