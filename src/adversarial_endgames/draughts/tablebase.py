"""Kingsrow WLD endgame database: the ground-truth oracle for draughts.

The database is read by tools/egdb_probe (built on the open-source egdb_intl
library; see tools/build_egdb_probe.sh), which runs as a subprocess and
answers one request per line on stdin/stdout. Values follow adversarial_endgames.wdl
(2 / 0 / -2 for the side to move), or None when the position cannot be
labeled.

The v2 database excludes positions where the side to move has a capture,
and its 7-8 piece slices may report "unknown" for an excluded side to move.
Both are resolved by searching: captures are forced and strictly reduce the
piece count, so the search always terminates. That resolution has two
implementations that must give identical labels:

  native      inside egdb_probe ("wdl" request); the default, and much faster
  reference   in Python, over pydraughts move generation (probe_wdl_reference)

adversarial_endgames.draughts.validate_native_oracle checks the two against each other. Set
ADVEND_DRAUGHTS_NATIVE_WDL=0 to use the reference implementation.
"""

import os
import subprocess
import tempfile

from adversarial_endgames.draughts.rules import parse_fen

# Raw values of egdb_intl's WLD_VALUE enum.
EGDB_SUBDB_UNAVAILABLE = -2
EGDB_UNKNOWN = 0
EGDB_WIN = 1
EGDB_LOSS = 2
EGDB_DRAW = 3
_RAW_TO_WDL = {EGDB_WIN: 2, EGDB_DRAW: 0, EGDB_LOSS: -2}

NATIVE_WDL = os.environ.get("ADVEND_DRAUGHTS_NATIVE_WDL", "1") != "0"

_probe = None


def square_to_egdb_bit(square):
    """egdb bitboards skip a ghost bit after every 10 squares (bits 10, 21, 32, 43)."""
    return (square - 1) + (square - 1) // 10


def fen_to_egdb(fen):
    """FEN -> (black bitboard, white bitboard, king bitboard, color char) in egdb_intl layout."""
    turn, white, black = parse_fen(fen)
    black_bb = white_bb = king_bb = 0
    for side, is_white in ((black, False), (white, True)):
        for square, is_king in side.items():
            bit = 1 << square_to_egdb_bit(square)
            if is_white:
                white_bb |= bit
            else:
                black_bb |= bit
            if is_king:
                king_bb |= bit
    return black_bb, white_bb, king_bb, "w" if turn == "W" else "b"


def open_tablebase(probe_binary, db_path, max_pieces=7, cache_mb=4096):
    """Start egdb_probe on the database (once per process); its stderr is shown if it fails to start."""
    global _probe
    if _probe is not None:
        return
    stderr_fd, stderr_path = tempfile.mkstemp(prefix="egdb_probe_", suffix=".log")
    _probe = subprocess.Popen(
        [probe_binary, db_path, str(max_pieces), str(cache_mb)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_fd, text=True, bufsize=1)
    os.close(stderr_fd)
    line = _probe.stdout.readline().strip()
    if line != "ready":
        _probe.kill()
        _probe.wait()
        _probe = None
        with open(stderr_path) as f:
            diagnostics = f.read().strip()
        os.unlink(stderr_path)
        raise RuntimeError(f"egdb_probe failed to start: {line!r}\n--- egdb_probe stderr ---\n{diagnostics}")
    os.unlink(stderr_path)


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


def request(line):
    """Send one request line to egdb_probe and return its reply line."""
    _probe.stdin.write(line + "\n")
    _probe.stdin.flush()
    return _probe.stdout.readline().strip()


def lookup_raw(fen):
    """The database's raw WLD_VALUE for a position (no capture resolution)."""
    black_bb, white_bb, king_bb, color = fen_to_egdb(fen)
    reply = request(f"{black_bb:x} {white_bb:x} {king_bb:x} {color}")
    if not reply or reply.startswith("error"):
        raise RuntimeError(f"egdb_probe error: {reply!r}")
    return int(reply)


def probe_wdl(board, unknown_budget=2):
    """WDL for the side to move (2 / 0 / -2), or None if it cannot be determined.

    unknown_budget: how many plies may be searched to resolve "unknown" values.
    """
    if NATIVE_WDL:
        black_bb, white_bb, king_bb, color = fen_to_egdb(board.fen)
        # A FEN can list a white and a black piece on the same square (the EA's
        # crossover produces these). Such a position has no bitboard form, so
        # it keeps going through the reference path, which labels it exactly as
        # it was labeled before the native oracle existed.
        if not black_bb & white_bb:
            return _probe_wdl_native(black_bb, white_bb, king_bb, color, unknown_budget)
    return probe_wdl_reference(board, unknown_budget)


def _probe_wdl_native(black_bb, white_bb, king_bb, color, unknown_budget):
    reply = request(f"wdl {black_bb:x} {white_bb:x} {king_bb:x} {color} {unknown_budget}")
    if reply == "none":
        return None
    if reply not in ("2", "0", "-2"):
        raise RuntimeError(f"egdb_probe wdl error: {reply!r} "
                           f"(is tools/egdb_probe built from the current egdb_probe.cpp?)")
    return int(reply)


def probe_wdl_reference(board, unknown_budget=2):
    """probe_wdl with captures and unknowns resolved by negamax in Python."""
    moves = board.legal_moves()
    if not moves:
        return -2  # no pieces or no moves: the side to move loses
    if moves[0].has_captures:
        return _negamax(board, moves, unknown_budget)
    raw = lookup_raw(board.fen)
    if raw in _RAW_TO_WDL:
        return _RAW_TO_WDL[raw]
    if raw == EGDB_UNKNOWN and unknown_budget > 0:
        return _negamax(board, moves, unknown_budget - 1)
    return None


def _negamax(board, moves, unknown_budget):
    best = -2
    saw_unknown = False
    for move in moves:
        child = board.copy()
        child.push(move)
        value = probe_wdl_reference(child, unknown_budget)
        if value is None:
            saw_unknown = True
            continue
        best = max(best, -value)
        if best == 2:
            return 2
    if saw_unknown and best < 2:
        return None
    return best
