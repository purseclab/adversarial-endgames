"""Win/draw/loss conventions shared by every tablebase oracle.

WDL values are always from the side to move's perspective: 2 = win,
0 = draw, -2 = loss. Chess Syzygy tables also return 1 (a "cursed" win that
the 50-move rule turns into a draw) and -1 (a "blessed" loss); outcome_class
folds those into draws, so a blunder is a move that lowers the outcome class.
"""

WIN, DRAW, LOSS = 2, 0, -2

# Returned in place of an engine move when a position was not sent to the
# engine because the oracle has nothing to test there: the side to move is
# already lost (no move can make it worse) or the tablebase cannot label it.
# The literal string is written to some output files, so it must not change.
NOT_QUERIED = "null"


def outcome_class(wdl):
    """1 for a win, 0 for a draw (cursed win and blessed loss included), -1 for a loss."""
    return int(wdl / 2)
