"""Chess positions: random generation, local moves through position space, and the blunder test.

Generated positions are static piece placements: white to move, no castling
rights, no en passant. A position is "playable" if it is legal and the game
is not over. The functions draw from Python's global `random`; their exact
sequence of draws is part of what makes seeded runs reproducible, so keep
it unchanged when editing.
"""

import random

import chess

from adversarial_endgames.chess import engine, tablebase
from adversarial_endgames.wdl import LOSS, NOT_QUERIED, outcome_class

NON_KING_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
COLORS = [chess.WHITE, chess.BLACK]


def is_playable(board):
    return board.is_valid() and not board.is_game_over()


def empty_squares(board):
    return [sq for sq in chess.SQUARES if board.piece_at(sq) is None]


def occupied_squares(board):
    return [sq for sq in chess.SQUARES if board.piece_at(sq) is not None]


def random_position(num_pieces):
    """Two non-adjacent kings plus num_pieces - 2 uniformly random non-king pieces on random squares.

    The result may still be illegal (e.g. side not to move in check); callers check.
    """
    board = chess.Board(None)
    white_king = random.choice(chess.SQUARES)
    forbidden = {white_king} | set(chess.SquareSet(chess.BB_KING_ATTACKS[white_king]))
    black_king = random.choice([sq for sq in chess.SQUARES if sq not in forbidden])
    board.set_piece_at(white_king, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(black_king, chess.Piece(chess.KING, chess.BLACK))
    for _ in range(2, num_pieces):
        square = random.choice(empty_squares(board))
        piece_type = random.choice(NON_KING_TYPES)
        color = random.choice(COLORS)
        board.set_piece_at(square, chess.Piece(piece_type, color))
    return board


def random_playable_position(num_pieces):
    """random_position, redrawn until playable."""
    while True:
        board = random_position(num_pieces)
        if is_playable(board):
            return board


def propose(board):
    """One random step through position space (the proposal kernel of MH, SA, RRHC, TS and EA mutation).

    Moves a random piece to a random empty square. With probability 1/2 the
    move is a "transform": the piece (never a king) is also replaced by a
    uniformly random non-king piece of either color. Symmetric, as MH requires.
    """
    proposal = board.copy(stack=False)
    transform = random.choice([True, False])

    sources = occupied_squares(proposal)
    if transform:
        sources = [sq for sq in sources if proposal.piece_type_at(sq) != chess.KING]
    source = random.choice(sources)
    destination = random.choice(empty_squares(proposal))

    piece = proposal.piece_at(source)
    proposal.remove_piece_at(source)
    if transform:
        piece = chess.Piece(random.choice(NON_KING_TYPES), random.choice(COLORS))
    proposal.set_piece_at(destination, piece)
    return proposal


def relocation_neighbors(board):
    """Playable positions reachable by moving one piece to an empty square (piece unchanged).

    The neighborhood used by the density measurement, in random order.
    """
    destinations = empty_squares(board)
    random.shuffle(destinations)
    sources = occupied_squares(board)

    neighbors = []
    for destination in destinations:
        random.shuffle(sources)
        for source in sources:
            neighbor = board.copy(stack=False)
            piece = neighbor.piece_at(source)
            neighbor.remove_piece_at(source)
            neighbor.set_piece_at(destination, piece)
            if is_playable(neighbor):
                neighbors.append(neighbor)
    return neighbors


def expand_neighbors(board, frontier, transform_prob=0.1):
    """Append board's playable neighbors to the AS-LE frontier (GetNeighbors in the paper).

    Every (empty square, piece) relocation is generated; each relocated
    non-king piece is independently replaced by a random non-king piece of
    random color with probability transform_prob.
    """
    destinations = empty_squares(board)
    random.shuffle(destinations)
    sources = occupied_squares(board)

    for destination in destinations:
        random.shuffle(sources)
        for source in sources:
            neighbor = board.copy(stack=False)
            piece = neighbor.piece_at(source)
            if piece.piece_type != chess.KING and random.random() < transform_prob:
                piece = chess.Piece(random.choice(NON_KING_TYPES), random.choice(COLORS))
            neighbor.remove_piece_at(source)
            neighbor.set_piece_at(destination, piece)
            if is_playable(neighbor):
                frontier.append(neighbor)


def all_neighbors(board):
    """Every relocation of one piece to an empty square, plus every retyping of a relocated non-king.

    The exhaustive neighborhood of steepest-ascent RRHC and tabu search, in
    random order. Not filtered for legality (the reward does that).
    """
    neighbors = []
    for source in occupied_squares(board):
        piece = board.piece_at(source)
        for destination in empty_squares(board):
            neighbor = board.copy(stack=False)
            neighbor.remove_piece_at(source)
            neighbor.set_piece_at(destination, piece)
            neighbors.append(neighbor)

            if piece.piece_type != chess.KING:
                for piece_type in NON_KING_TYPES:
                    for color in COLORS:
                        retyped = board.copy(stack=False)
                        retyped.remove_piece_at(source)
                        retyped.set_piece_at(destination, chess.Piece(piece_type, color))
                        neighbors.append(retyped)

    random.shuffle(neighbors)
    return neighbors


def blunder_severity(board, limit):
    """Ask the engine for a move and grade it against the tablebase: (severity, engine move).

    severity is the number of outcome classes the move gives away: 0 (none),
    1 (win -> draw or draw -> loss), or 2 (win -> loss, or the engine returned
    an illegal move or none, in which case the move is None). Positions already
    lost for the side to move are not sent to the engine: (0.0, NOT_QUERIED).
    Costs one engine search and one or two tablebase probes. The board must be playable.
    """
    wdl_before = int(tablebase.probe_wdl(board))
    if wdl_before == LOSS:
        return 0.0, NOT_QUERIED
    engine_move = engine.best_move(board, limit)
    if not board.is_legal(engine_move):
        return 2.0, None
    board.push(engine_move)
    if outcome_class(wdl_before) == 0:
        # From a draw the only possible blunder is a losing move, so the probe
        # of the reply only needs to tell "opponent wins" from the rest.
        wdl_before = -1
    wdl_after = -int(tablebase.probe_wdl_ab(board, alpha=-wdl_before))
    board.pop()
    return 1.0 * (outcome_class(wdl_before) - outcome_class(wdl_after)), engine_move


def engine_is_fooled(board, limit):
    """(whether the engine's move lowers the outcome class, engine move); see blunder_severity."""
    severity, engine_move = blunder_severity(board, limit)
    return severity > 0, engine_move


def move_label(move):
    """How an engine move is written to the results CSVs."""
    return move.uci() if move else "illegal"
