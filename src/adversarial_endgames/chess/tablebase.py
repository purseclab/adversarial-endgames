"""Syzygy endgame tablebases: the ground-truth oracle for chess.

Values follow adversarial_endgames.wdl (side to move; 2 win, 1 cursed win, 0 draw,
-1 blessed loss, -2 loss). One tablebase handle is shared per process.
"""

import chess
import chess.syzygy

_tablebase = None


def open_tablebase(path, max_fds=512):
    global _tablebase
    _tablebase = chess.syzygy.open_tablebase(path, max_fds=max_fds)


def close_tablebase():
    global _tablebase
    if _tablebase is not None:
        _tablebase.close()
        _tablebase = None


def probe_wdl(board):
    """Exact WDL of the position."""
    return _tablebase.probe_wdl(board)


def probe_wdl_ab(board, alpha=-2, beta=2):
    """WDL searched with an (alpha, beta) window: exact inside the window, a bound outside.

    Cheaper than probe_wdl when only one side of a threshold matters.
    """
    return _tablebase.probe_ab(board, alpha, beta)[0]
