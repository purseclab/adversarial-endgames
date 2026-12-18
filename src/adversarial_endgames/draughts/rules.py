"""Draughts board representation: pydraughts boards, inspected and built through their FEN.

FEN example: "W:W19,K4:B12,30" (side to move, then each side's squares; a K
prefix marks a king). Squares are numbered 1..50. White moves toward 1 and
promotes on 1-5; black moves toward 50 and promotes on 46-50, so a man may
never stand on its own promotion row.

Parsed positions are (turn, white, black), with turn "W" or "B" and each
side a dict {square: is_king}.
"""

from draughts import Board

SQUARES = list(range(1, 51))
WHITE_PROMOTION_SQUARES = set(range(1, 6))
BLACK_PROMOTION_SQUARES = set(range(46, 51))


def promotion_squares(color):
    return WHITE_PROMOTION_SQUARES if color == "W" else BLACK_PROMOTION_SQUARES


def placement_squares(empty_squares, color, is_king):
    """The squares among empty_squares where this piece may stand (men not on their promotion row)."""
    if is_king:
        return empty_squares
    forbidden = promotion_squares(color)
    return [sq for sq in empty_squares if sq not in forbidden]


def parse_fen(fen):
    """'W:W19,K4:B12,30' -> (turn, {square: is_king} for white, same for black)."""
    parts = fen.strip().split(":")
    turn = parts[0]
    white, black = {}, {}
    for part in parts[1:]:
        side = white if part[0] == "W" else black
        for token in part[1:].split(","):
            token = token.strip()
            if not token:
                continue
            if token[0] in "Kk":
                side[int(token[1:])] = True
            else:
                side[int(token)] = False
    return turn, white, black


def build_fen(turn, white, black):
    def side_fen(side):
        return ",".join(("K" if is_king else "") + str(sq) for sq, is_king in sorted(side.items()))
    return f"{turn}:W{side_fen(white)}:B{side_fen(black)}"


def make_board(fen):
    return Board(variant="standard", fen=fen)


def piece_count(board):
    _, white, black = parse_fen(board.fen)
    return len(white) + len(black)
