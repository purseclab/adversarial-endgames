"""The xiangqi engine under test: Pikafish (or another UCI xiangqi engine), over a minimal UCI client.

python-chess cannot parse xiangqi moves, hence the hand-rolled client. One
engine process is shared per process; its working directory is the binary's
directory.
"""

import os
import subprocess

_engine = None


def _send(line):
    _engine.stdin.write(line + "\n")
    _engine.stdin.flush()


def _wait_for(token):
    while True:
        line = _engine.stdout.readline()
        if not line:
            raise RuntimeError("engine terminated unexpectedly")
        if line.strip().startswith(token):
            return line.strip()


def open_engine(engine_path, threads=1, hash_mb=16):
    global _engine
    if _engine is not None:
        return
    _engine = subprocess.Popen(
        [engine_path], cwd=os.path.dirname(engine_path),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    _send("uci")
    _wait_for("uciok")
    _send(f"setoption name Threads value {threads}")
    _send(f"setoption name Hash value {hash_mb}")
    _send("isready")
    _wait_for("readyok")


def close_engine():
    global _engine
    if _engine is not None:
        try:
            _send("quit")
        except (BrokenPipeError, OSError):
            pass
        _engine.wait(timeout=10)
        _engine.stdin.close()
        _engine.stdout.close()
        _engine = None


def best_move(fen, nodes):
    """The engine's move at a node limit, in engine notation, or None if it gave none.

    The engine state is cleared first (ucinewgame) so nothing leaks between
    unrelated positions.
    """
    _send("ucinewgame")
    _send("isready")
    _wait_for("readyok")
    _send(f"position fen {fen}")
    _send(f"go nodes {nodes}")
    parts = _wait_for("bestmove").split()
    if len(parts) < 2 or parts[1] in ("(none)", "none"):
        return None
    return parts[1]
