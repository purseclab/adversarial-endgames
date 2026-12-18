"""Xiangqi positions: random generation, local moves through position space, and the blunder test.

Mirrors adversarial_endgames.chess.positions. Like chess, each side has exactly one king,
which may relocate within its palace but never transform. Non-king pieces
respect per-side maxima (PIECE_MAXIMA) and their placement squares. The
functions draw from Python's global `random`; their exact sequence of draws
is part of what makes seeded runs reproducible, so keep it unchanged.
"""

import random

from adversarial_endgames.wdl import LOSS, NOT_QUERIED, outcome_class
from adversarial_endgames.xiangqi import engine, tablebase
from adversarial_endgames.xiangqi.rules import (ALL_SQUARES, build_fen, letter, parse_fen, placement_set,
                                                placement_squares)

# Per-side maxima: those of a real game, except pawns, which the tablebases cap at 3.
PIECE_MAXIMA = {"R": 2, "N": 2, "C": 2, "A": 2, "B": 2, "P": tablebase.MAX_PAWNS_PER_SIDE}
NON_KING_TYPES = list(PIECE_MAXIMA)


def is_playable(fen):
    """Legal, inside tablebase coverage, and not terminal: one probe answers all three.

    The probe returns None outside coverage or for illegal positions (facing
    kings, side not to move in check), and otherwise one entry per legal
    move, so an empty move set means the game is over.
    """
    _, children = tablebase.probe(fen)
    return children is not None and len(children) > 0


def random_position(num_pieces):
    """Both kings, then num_pieces - 2 random pieces, each on a random free placement square.

    Piece 2 is red and piece 3 black (when present), so each side has a
    non-king piece from 4 pieces on; the rest take random colors. Types are
    drawn among those still under their maximum. A piece with no free
    placement square is skipped (so the position may have fewer pieces).
    """
    turn = random.choice(["w", "b"])
    pieces = {}
    counts = {"w": {}, "b": {}}
    for king in ("K", "k"):
        pieces[random.choice([sq for sq in placement_squares(king) if sq not in pieces])] = king
    for index in range(2, num_pieces):
        color = "w" if index == 2 else ("b" if index == 3 else random.choice(["w", "b"]))
        options = [t for t in NON_KING_TYPES if counts[color].get(t, 0) < PIECE_MAXIMA[t]]
        piece_type = random.choice(options)
        piece = letter(color, piece_type)
        candidates = [sq for sq in placement_squares(piece) if sq not in pieces]
        if not candidates:
            continue
        pieces[random.choice(candidates)] = piece
        counts[color][piece_type] = counts[color].get(piece_type, 0) + 1
    return build_fen(turn, pieces)


def random_playable_position(num_pieces):
    """random_position, redrawn until playable."""
    while True:
        fen = random_position(num_pieces)
        if is_playable(fen):
            return fen


def transform_options(other_pieces):
    """(color, type) pairs a piece may become without exceeding the per-side maxima, given the other pieces.

    Never empty at tablebase sizes (at most 5 non-king pieces vs 12 pairs).
    """
    counts = {}
    for piece in other_pieces.values():
        if piece.upper() != "K":
            counts[piece] = counts.get(piece, 0) + 1
    return [(color, t) for color in ("w", "b") for t in NON_KING_TYPES
            if counts.get(letter(color, t), 0) < PIECE_MAXIMA[t]]


def propose(fen):
    """One random step through position space (the proposal kernel of MH, SA, RRHC, TS and EA mutation).

    Moves a random piece to a random free square of its placement set. With
    probability 1/2 a non-king piece is also transformed to a random color
    and type, within the per-side maxima.
    """
    turn, pieces = parse_fen(fen)
    transform = random.choice([True, False])
    source, piece = random.choice(list(pieces.items()))
    del pieces[source]

    new_piece = piece
    if transform and piece.upper() != "K":
        color, piece_type = random.choice(transform_options(pieces))
        new_piece = letter(color, piece_type)

    candidates = [sq for sq in placement_squares(new_piece) if sq not in pieces]
    if not candidates:
        # The transformed piece has nowhere to go (e.g. every advisor square of
        # that color is taken): relocate the original piece instead; at least
        # its own source square is free.
        new_piece = piece
        candidates = [sq for sq in placement_squares(new_piece) if sq not in pieces]
    pieces[random.choice(candidates)] = new_piece
    return build_fen(turn, pieces)


def relocation_neighbors(fen):
    """Playable positions reachable by moving one piece to a free placement square (piece and turn unchanged).

    The neighborhood used by the density measurement, in random order.
    """
    turn, pieces = parse_fen(fen)
    neighbors = []
    piece_items = list(pieces.items())
    random.shuffle(piece_items)
    for source, piece in piece_items:
        destinations = [sq for sq in placement_squares(piece) if sq not in pieces]
        random.shuffle(destinations)
        for destination in destinations:
            new_pieces = dict(pieces)
            del new_pieces[source]
            new_pieces[destination] = piece
            neighbor = build_fen(turn, new_pieces)
            if is_playable(neighbor):
                neighbors.append(neighbor)
    return neighbors


def expand_neighbors(fen, frontier):
    """Append the position's playable neighbors to the AS-LE frontier (GetNeighbors in the paper).

    Every (free square, piece) relocation within the placement sets is
    generated; each relocated non-king piece is independently transformed
    (within the maxima) with probability 1/10.
    """
    turn, pieces = parse_fen(fen)
    piece_items = list(pieces.items())
    random.shuffle(piece_items)
    destinations = [sq for sq in ALL_SQUARES if sq not in pieces]
    random.shuffle(destinations)

    for destination in destinations:
        random.shuffle(piece_items)
        for source, piece in piece_items:
            remaining = dict(pieces)
            del remaining[source]
            new_piece = piece
            if piece.upper() != "K" and random.randint(0, 9) == 0:
                color, piece_type = random.choice(transform_options(remaining))
                new_piece = letter(color, piece_type)
            if destination not in placement_set(new_piece):
                continue
            remaining[destination] = new_piece
            neighbor = build_fen(turn, remaining)
            if is_playable(neighbor):
                frontier.append(neighbor)


def all_neighbors(fen):
    """Every relocation of one piece to a free placement square, in every allowed color and type.

    The exhaustive neighborhood of steepest-ascent RRHC and tabu search, in
    random order. Kings only relocate. At 6 pieces a sweep is roughly
    1500-2500 positions.
    """
    turn, pieces = parse_fen(fen)
    occupied = set(pieces)
    neighbors = []
    for source, piece in pieces.items():
        remaining = dict(pieces)
        del remaining[source]
        if piece.upper() == "K":
            variants = [piece]
        else:
            variants = [letter(color, t) for color, t in transform_options(remaining)]
        for new_piece in variants:
            for destination in placement_squares(new_piece):
                if destination in occupied:
                    continue
                new_pieces = dict(remaining)
                new_pieces[destination] = new_piece
                neighbors.append(build_fen(turn, new_pieces))
    random.shuffle(neighbors)
    return neighbors


def blunder_severity(fen, nodes, root_wdl, children):
    """Grade the engine's move using an existing probe of the position: (severity, engine move).

    severity: 0 (no mistake), 1 (outcome class lowered by one), 2 (win ->
    loss, or the engine gave no legal move, in which case the move is None).
    Positions lost for the side to move are not graded: (0.0, NOT_QUERIED).
    """
    if root_wdl == LOSS:
        return 0.0, NOT_QUERIED
    engine_move = engine.best_move(fen, nodes)
    if engine_move is None or engine_move not in children:
        return 2.0, None
    return 1.0 * (outcome_class(root_wdl) - outcome_class(children[engine_move])), engine_move


def engine_is_fooled(fen, nodes):
    """(whether the engine's move lowers the outcome class, engine move).

    (False, None) if the position is not playable; (False, NOT_QUERIED) if
    it is lost for the side to move; (True, None) if the engine gave no
    legal move.
    """
    root_wdl, children = tablebase.probe(fen)
    if not children:
        return False, None
    severity, engine_move = blunder_severity(fen, nodes, root_wdl, children)
    return severity > 0, engine_move


def move_label(move):
    """How an engine move is written to the results CSVs."""
    return move if move is not None else "illegal"
