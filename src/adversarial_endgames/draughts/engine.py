"""The draughts engine under test: Scan (or another Hub-protocol engine) via pydraughts.

Endgame bitbases are disabled (bb-size 0) so the engine cannot consult
tablebases itself. One engine process is shared per process.
"""

from draughts.engine import HubEngine

_engine = None


def open_engine(engine_path, engine_cwd=None, threads=1, tt_size=20):
    global _engine
    if _engine is not None:
        return _engine
    _engine = HubEngine([engine_path, "hub"], cwd=engine_cwd)
    _engine.setoption("variant", "normal")
    _engine.setoption("book", False)
    _engine.setoption("threads", threads)
    _engine.setoption("tt-size", tt_size)
    _engine.setoption("bb-size", 0)
    _engine.init()
    return _engine


def close_engine():
    global _engine
    if _engine is not None:
        try:
            _engine.quit()
        except Exception:
            pass
        _engine.kill_process()
        _engine = None


def best_move(board, limit):
    """The engine's move, or None if its reply could not be parsed as a legal move (treated as a blunder).

    The transposition table is cleared first ("new-game") so no state leaks
    between unrelated positions.
    """
    _engine.send("new-game")
    try:
        return _engine.play(board, limit, ponder=False).move
    except Exception:
        return None
