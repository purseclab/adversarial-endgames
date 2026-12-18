"""chessdb.cn DTC endgame tablebases: the ground-truth oracle for xiangqi.

The tables are read by tools/xqtb_probe (see tools/xqtb/), which runs as a
subprocess and answers one FEN per line. They are correct under the
perpetual check/chase rules. One probe returns the root score and a score for
every legal move, all for the side to move, so grading an engine move needs
no second probe. Values follow adversarial_endgames.wdl (2 / 0 / -2).
"""

import subprocess

# The tablebases exclude positions with 4 or more pawns on a side.
MAX_PAWNS_PER_SIDE = 3

_probe = None


def open_tablebase(probe_binary, db_path, group_dat, cache_mb=4096):
    """Start xqtb_probe on the tablebases (once per process)."""
    global _probe
    if _probe is not None:
        return
    _probe = subprocess.Popen(
        [probe_binary, db_path, group_dat, str(cache_mb)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    line = _probe.stdout.readline().strip()
    if line != "ready":
        raise RuntimeError(f"xqtb_probe failed to start: {line!r}")


def close_tablebase():
    global _probe
    if _probe is not None:
        try:
            _probe.stdin.write("quit\n")
            _probe.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        _probe.wait(timeout=10)
        _probe.stdin.close()
        _probe.stdout.close()
        _probe = None


def _score_to_wdl(score):
    if score > 0:
        return 2
    if score < 0:
        return -2
    return 0


def probe(fen):
    """(root WDL, {engine-notation move: WDL after it}), both for the side to move.

    (None, None) if the position is illegal or outside the installed
    tablebases. A terminal position has an empty move dict.
    """
    _probe.stdin.write(fen.split(" - ")[0] + "\n")
    _probe.stdin.flush()
    reply = _probe.stdout.readline().strip()
    if not reply or reply == "none":
        return None, None
    root, *moves = reply.split()
    children = {}
    for token in moves:
        move, score = token.split(":")
        children[move] = _score_to_wdl(int(score))
    return _score_to_wdl(int(root)), children


def probe_wdl(fen):
    return probe(fen)[0]
