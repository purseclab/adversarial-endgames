"""Xiangqi board representation: FEN strings, squares and move notation.

Positions are plain FEN strings; there are no board objects. Parsed
positions are (turn, {(file, rank): piece letter}), with turn "w" (red) or
"b" (black), files 0-8, ranks 0-9 from red's side, and uppercase letters for
red: K king, A advisor, B elephant, N horse, R chariot, C cannon, P pawn.

Rules come from pyffish (Fairy-Stockfish bindings), which numbers ranks
1-10, while Pikafish and the tablebase probe use 0-9; convert moves with
to_engine_move / from_engine_move. Moves elsewhere in this package are in engine
notation.
"""

import re

import pyffish

VARIANT = "xiangqi"

# Where each piece type may stand, from red's side (black mirrors the ranks).
RED_KING_SQUARES = [(f, r) for f in (3, 4, 5) for r in (0, 1, 2)]
RED_ADVISOR_SQUARES = [(3, 0), (5, 0), (4, 1), (3, 2), (5, 2)]
RED_ELEPHANT_SQUARES = [(2, 0), (6, 0), (0, 2), (4, 2), (8, 2), (2, 4), (6, 4)]
# Pawns: before the river (ranks 3-4) only on the five pawn files; past it on any file.
RED_PAWN_SQUARES = [(f, r) for f in (0, 2, 4, 6, 8) for r in (3, 4)] + \
                   [(f, r) for f in range(9) for r in range(5, 10)]
ALL_SQUARES = [(f, r) for f in range(9) for r in range(10)]


def _mirror(squares):
    return [(f, 9 - r) for f, r in squares]


def placement_squares(piece):
    """The squares where a piece (letter, uppercase red) may stand in a legal game."""
    piece_type = piece.upper()
    if piece_type == "K":
        squares = RED_KING_SQUARES
    elif piece_type == "A":
        squares = RED_ADVISOR_SQUARES
    elif piece_type == "B":
        squares = RED_ELEPHANT_SQUARES
    elif piece_type == "P":
        squares = RED_PAWN_SQUARES
    else:  # R, N, C go anywhere
        squares = ALL_SQUARES
    return squares if piece.isupper() else _mirror(squares)


_placement_sets = {}


def placement_set(piece):
    """placement_squares(piece) as a cached frozenset, for membership tests."""
    squares = _placement_sets.get(piece)
    if squares is None:
        squares = _placement_sets[piece] = frozenset(placement_squares(piece))
    return squares


def letter(color, piece_type):
    """Piece letter for color "w"/"b" and an uppercase piece type."""
    return piece_type if color == "w" else piece_type.lower()


def build_fen(turn, pieces):
    """(turn, {(file, rank): letter}) -> FEN, always with a canonical "- - 0 1" tail."""
    rows = []
    for rank in range(9, -1, -1):
        row = ""
        empty = 0
        for file in range(9):
            piece = pieces.get((file, rank))
            if piece is None:
                empty += 1
            else:
                if empty:
                    row += str(empty)
                    empty = 0
                row += piece
        if empty:
            row += str(empty)
        rows.append(row)
    return "/".join(rows) + f" {turn} - - 0 1"


def parse_fen(fen):
    """FEN -> (turn, {(file, rank): letter})."""
    placement, turn = fen.split()[:2]
    pieces = {}
    for index, row in enumerate(placement.split("/")):
        rank = 9 - index
        file = 0
        for char in row:
            if char.isdigit():
                file += int(char)
            else:
                pieces[(file, rank)] = char
                file += 1
    return turn, pieces


def piece_count(fen):
    return len(parse_fen(fen)[1])


_SQUARE_PYFFISH = re.compile(r"([a-i])(10|[1-9])")
_SQUARE_ENGINE = re.compile(r"([a-i])([0-9])")


def to_engine_move(move):
    """pyffish move (ranks 1-10) -> engine/probe move (ranks 0-9)."""
    return "".join(f + str(int(r) - 1) for f, r in _SQUARE_PYFFISH.findall(move))


def from_engine_move(move):
    """engine/probe move (ranks 0-9) -> pyffish move (ranks 1-10)."""
    return "".join(f + str(int(r) + 1) for f, r in _SQUARE_ENGINE.findall(move))


def legal_moves(fen):
    """Legal moves, in engine notation."""
    return [to_engine_move(m) for m in pyffish.legal_moves(VARIANT, fen, [])]


def push(fen, engine_move):
    """The FEN after playing an engine-notation move."""
    return pyffish.get_fen(VARIANT, fen, [from_engine_move(engine_move)])
