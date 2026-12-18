"""Draughts positions: random generation, local moves through position space, and the blunder test.

Mirrors adversarial_endgames.chess.positions. Draughts has no unique piece, so where chess
keeps the kings fixed, draughts instead keeps both sides nonempty. The
functions draw from Python's global `random`; their exact sequence of draws
is part of what makes seeded runs reproducible, so keep it unchanged.
"""

import random

from adversarial_endgames.draughts import engine, tablebase
from adversarial_endgames.draughts.rules import (SQUARES, build_fen, make_board, parse_fen, placement_squares,
                                                 promotion_squares)
from adversarial_endgames.wdl import LOSS, NOT_QUERIED, outcome_class


def is_playable(board):
    """Both sides have pieces and the side to move has a legal move.

    pydraughts accepts one-sided boards and still reports legal moves for
    them, so the sides are checked explicitly. (board.is_over() covers "no
    legal move", and is far cheaper than generating the moves.)
    """
    _, white, black = parse_fen(board.fen)
    if not white or not black:
        return False
    return not board.is_over()


def random_position(num_pieces):
    """Random side to move; piece 0 white, piece 1 black, the rest random colors.

    Each piece is a man or king with equal probability, on a random empty
    square (men never on their promotion row).
    """
    turn = random.choice(["W", "B"])
    white, black = {}, {}
    empty = list(SQUARES)
    for index in range(num_pieces):
        color = "W" if index == 0 else ("B" if index == 1 else random.choice(["W", "B"]))
        is_king = random.choice([True, False])
        square = random.choice(placement_squares(empty, color, is_king))
        empty.remove(square)
        (white if color == "W" else black)[square] = is_king
    return make_board(build_fen(turn, white, black))


def random_playable_position(num_pieces):
    """random_position, redrawn until playable."""
    while True:
        board = random_position(num_pieces)
        if is_playable(board):
            return board


def propose(board):
    """One random step through position space (the proposal kernel of MH, SA, RRHC, TS and EA mutation).

    Moves a random piece to a random empty square. With probability 1/2 the
    piece is also transformed to a random color and man/king, except that a
    side's last piece keeps its color.
    """
    turn, white, black = parse_fen(board.fen)
    transform = random.choice([True, False])

    pieces = [("W", sq) for sq in white] + [("B", sq) for sq in black]
    color, source = random.choice(pieces)
    is_king = (white if color == "W" else black).pop(source)

    if transform:
        color = random.choice(["W", "B"])
        if not white:
            color = "W"
        elif not black:
            color = "B"
        is_king = random.choice([True, False])

    occupied = set(white) | set(black)
    empty = [sq for sq in SQUARES if sq not in occupied]
    destination = random.choice(placement_squares(empty, color, is_king))
    (white if color == "W" else black)[destination] = is_king
    return make_board(build_fen(turn, white, black))


def _pieces(white, black):
    return [("W", sq, is_king) for sq, is_king in white.items()] + \
           [("B", sq, is_king) for sq, is_king in black.items()]


def relocation_neighbors(board):
    """Playable positions reachable by moving one piece to an empty square (piece and turn unchanged).

    The neighborhood used by the density measurement, in random order.
    """
    turn, white, black = parse_fen(board.fen)
    pieces = _pieces(white, black)
    occupied = set(white) | set(black)
    destinations = [sq for sq in SQUARES if sq not in occupied]
    random.shuffle(destinations)

    neighbors = []
    for destination in destinations:
        random.shuffle(pieces)
        for color, source, is_king in pieces:
            if not is_king and destination in promotion_squares(color):
                continue
            new_white, new_black = dict(white), dict(black)
            side = new_white if color == "W" else new_black
            del side[source]
            side[destination] = is_king
            neighbor = make_board(build_fen(turn, new_white, new_black))
            if is_playable(neighbor):
                neighbors.append(neighbor)
    return neighbors


def expand_neighbors(board, frontier):
    """Append board's playable neighbors to the AS-LE frontier (GetNeighbors in the paper).

    Every (empty square, piece) relocation is generated; each relocated piece
    is independently transformed to a random color and man/king with
    probability 1/10.
    """
    turn, white, black = parse_fen(board.fen)
    pieces = _pieces(white, black)
    occupied = set(white) | set(black)
    destinations = [sq for sq in SQUARES if sq not in occupied]
    random.shuffle(destinations)

    for destination in destinations:
        random.shuffle(pieces)
        for color, source, is_king in pieces:
            new_color, new_king = color, is_king
            if random.randint(0, 9) == 0:
                new_color = random.choice(["W", "B"])
                new_king = random.choice([True, False])
            if not new_king and destination in promotion_squares(new_color):
                continue
            new_white, new_black = dict(white), dict(black)
            del (new_white if color == "W" else new_black)[source]
            (new_white if new_color == "W" else new_black)[destination] = new_king
            neighbor = make_board(build_fen(turn, new_white, new_black))
            if is_playable(neighbor):
                frontier.append(neighbor)


def all_neighbors(board):
    """Every relocation of one piece to an empty square, in every color and man/king variant.

    The exhaustive neighborhood of steepest-ascent RRHC and tabu search, in
    random order. Skips men on their promotion row and variants that would
    leave a side without pieces.
    """
    turn, white, black = parse_fen(board.fen)
    occupied = set(white) | set(black)
    empty = [sq for sq in SQUARES if sq not in occupied]

    neighbors = []
    for color, source, _ in _pieces(white, black):
        last_of_side = len(white if color == "W" else black) == 1
        for destination in empty:
            for new_color in ("W", "B"):
                if new_color != color and last_of_side:
                    continue
                for new_king in (True, False):
                    if not new_king and destination in promotion_squares(new_color):
                        continue
                    new_white, new_black = dict(white), dict(black)
                    del (new_white if color == "W" else new_black)[source]
                    (new_white if new_color == "W" else new_black)[destination] = new_king
                    neighbors.append(make_board(build_fen(turn, new_white, new_black)))

    random.shuffle(neighbors)
    return neighbors


def blunder_severity(board, limit):
    """Ask the engine for a move and grade it against the database: (severity, engine move).

    severity: 0 (no mistake), 1 (outcome class lowered by one), 2 (win -> loss,
    or the engine reply could not be parsed, in which case the move is None).
    Positions lost for the side to move, or that the database cannot label
    (before or after the engine's move), are not graded: (0.0, NOT_QUERIED).
    """
    wdl_before = tablebase.probe_wdl(board)
    if wdl_before is None or wdl_before == LOSS:
        return 0.0, NOT_QUERIED
    engine_move = engine.best_move(board, limit)
    if engine_move is None:
        return 2.0, None
    child = board.copy()
    child.push(engine_move)
    child_wdl = tablebase.probe_wdl(child)
    if child_wdl is None:
        return 0.0, NOT_QUERIED
    return 1.0 * (outcome_class(wdl_before) - outcome_class(-child_wdl)), engine_move


def engine_is_fooled(board, limit):
    """(whether the engine's move lowers the outcome class, engine move); (False, None) if not playable."""
    if not is_playable(board):
        return False, None
    severity, engine_move = blunder_severity(board, limit)
    return severity > 0, engine_move


def move_label(move):
    """How an engine move is written to the results CSVs."""
    return move.pdn_move if hasattr(move, "pdn_move") else "illegal"
