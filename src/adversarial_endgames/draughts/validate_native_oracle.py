"""Check the native draughts oracle in tools/egdb_probe against the Python reference.

The probe's built-in move generator and its "wdl" request replace pydraughts
move generation inside the oracle (adversarial_endgames.draughts.tablebase.probe_wdl). The
labels decide which positions count as adversarial, so the native path must
agree with the reference implementation exactly. Three checks, all against
pydraughts as the reference:

  moves   successor positions of random positions with 2..--max-move-pieces
          pieces (king-heavy mixes included, to exercise multi-captures and
          the majority-capture rule)
  wdl     oracle labels on uniformly random positions
  fens    oracle labels on positions from existing runs (--fens-glob), their
          one-piece-relocation neighbors, and their successors: the positions
          the searches actually query

Run it after rebuilding egdb_probe:
    python -m adversarial_endgames.draughts.validate_native_oracle
Runs every check and exits non-zero if any position mismatched.
"""

import argparse
import collections
import glob
import os
import random
import sys
import time

from adversarial_endgames import paths
from adversarial_endgames.draughts import tablebase
from adversarial_endgames.draughts.common import add_draughts_args
from adversarial_endgames.draughts.rules import SQUARES, build_fen, make_board, parse_fen, promotion_squares


def random_fen(num_pieces, king_prob):
    """Piece 0 white, piece 1 black, the rest random; men on their promotion row become kings."""
    turn = random.choice(["W", "B"])
    white, black = {}, {}
    for index, square in enumerate(random.sample(SQUARES, num_pieces)):
        color = "W" if index == 0 else ("B" if index == 1 else random.choice(["W", "B"]))
        is_king = random.random() < king_prob
        if not is_king and square in promotion_squares(color):
            is_king = True
        (white if color == "W" else black)[square] = is_king
    return build_fen(turn, white, black)


def canonical(fen):
    turn, white, black = parse_fen(fen)
    return turn, tuple(sorted(white.items())), tuple(sorted(black.items()))


def native_moves(fen):
    """(has captures, set of canonical successor positions) from the probe's move generator."""
    black_bb, white_bb, king_bb, color = tablebase.fen_to_egdb(fen)
    tokens = tablebase.request(f"moves {black_bb:x} {white_bb:x} {king_bb:x} {color}").split()
    if not tokens or tokens[0] not in ("c", "q"):
        raise RuntimeError(f"egdb_probe moves error: {tokens!r}")
    next_turn = "B" if color == "w" else "W"
    successors = set()
    for token in tokens[2:]:
        black, white, king = (int(x, 16) for x in token.split(","))
        white_pieces, black_pieces = [], []
        for square in SQUARES:
            bit = 1 << tablebase.square_to_egdb_bit(square)
            if white & bit:
                white_pieces.append((square, bool(king & bit)))
            elif black & bit:
                black_pieces.append((square, bool(king & bit)))
        successors.add((next_turn, tuple(white_pieces), tuple(black_pieces)))
    assert len(successors) == int(tokens[1])
    return tokens[0] == "c", successors


def reference_moves(board):
    moves = board.legal_moves()
    successors = set()
    for move in moves:
        child = board.copy()
        child.push(move)
        successors.add(canonical(child.fen))
    return bool(moves) and bool(moves[0].has_captures), successors


def check_moves(args):
    mismatches = 0
    stats = collections.Counter()
    for _ in range(args.num_moves):
        fen = random_fen(random.randint(2, args.max_move_pieces), random.choice([0.0, 0.2, 0.5, 0.8, 1.0]))
        reference_captures, reference = reference_moves(make_board(fen))
        native_captures, native = native_moves(fen)
        stats["captures" if reference_captures else ("quiet" if reference else "no_moves")] += 1
        if reference != native or (reference and reference_captures != native_captures):
            mismatches += 1
            if mismatches <= 10:
                print(f"MOVES MISMATCH {fen}\n  only reference: {sorted(reference - native)}"
                      f"\n  only native:    {sorted(native - reference)}")
    print(f"moves: {args.num_moves} positions ({dict(stats)}), {mismatches} mismatches")
    return mismatches


def compare_wdl(fens, label):
    assert tablebase.NATIVE_WDL, "unset ADVEND_DRAUGHTS_NATIVE_WDL to test the native oracle"
    mismatches = 0
    stats = collections.Counter()
    reference_time = native_time = 0.0
    for fen in fens:
        board = make_board(fen)
        start = time.perf_counter()
        reference = tablebase.probe_wdl_reference(board)
        reference_time += time.perf_counter() - start
        start = time.perf_counter()
        native = tablebase.probe_wdl(board)
        native_time += time.perf_counter() - start
        stats[reference] += 1
        if reference != native:
            mismatches += 1
            if mismatches <= 10:
                print(f"WDL MISMATCH {fen}: reference {reference}, native {native}")
    n = max(len(fens), 1)
    print(f"{label}: {len(fens)} positions (labels {dict(stats)}), {mismatches} mismatches; "
          f"reference {1000 * reference_time / n:.2f} ms, native {1000 * native_time / n:.3f} ms per call")
    return mismatches


def check_wdl(args):
    fens = [random_fen(random.randint(2, args.tablebase_max_pieces), random.choice([0.0, 0.3, 0.5, 0.7, 1.0]))
            for _ in range(args.num_wdl)]
    return compare_wdl(fens, "wdl (uniform)")


def random_relocations(fen, count):
    """count positions each made by moving one random piece to a random allowed empty square."""
    turn, white, black = parse_fen(fen)
    out = []
    for _ in range(count):
        new_white, new_black = dict(white), dict(black)
        color = random.choice([c for c, side in (("W", new_white), ("B", new_black)) if side])
        side = new_white if color == "W" else new_black
        source = random.choice(list(side))
        is_king = side.pop(source)
        empty = [sq for sq in SQUARES if sq not in new_white and sq not in new_black and sq != source]
        allowed = [sq for sq in empty if is_king or sq not in promotion_squares(color)]
        side[random.choice(allowed)] = is_king
        out.append(build_fen(turn, new_white, new_black))
    return out


def check_fens(args):
    files = sorted(glob.glob(os.path.expanduser(args.fens_glob), recursive=True))
    if not files:
        print(f"fens: no files match {args.fens_glob}; skipped")
        return 0
    seeds = []
    for path in files:
        with open(path) as f:
            for line in f:
                line = line.strip().rstrip(",").rstrip()
                if ", " in line:
                    line = line.rsplit(", ", 1)[0]
                if line:
                    seeds.append(line)
    random.shuffle(seeds)
    seeds = seeds[:args.num_fens]
    fens = []
    for fen in seeds:
        fens.append(fen)
        fens.extend(random_relocations(fen, 2))
        board = make_board(fen)
        for move in board.legal_moves()[:3]:
            child = board.copy()
            child.push(move)
            fens.append(child.fen)
    return compare_wdl(fens, f"wdl (run positions, {len(seeds)} seeds from {len(files)} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_draughts_args(parser, cache_mb_default=4096)
    parser.add_argument("--max-move-pieces", type=int, default=14,
                        help="Largest piece count for the move-generator check.")
    parser.add_argument("--num-moves", type=int, default=20000)
    parser.add_argument("--num-wdl", type=int, default=5000)
    parser.add_argument("--num-fens", type=int, default=1000)
    parser.add_argument("--fens-glob",
                        default=os.path.join(paths.output_root(), "fens_v2", "draughts_Scan_us__move_n*", "*",
                                             "fens_*.csv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    tablebase.open_tablebase(args.probe_binary, args.tablebase_path,
                             max_pieces=args.tablebase_max_pieces, cache_mb=args.tablebase_cache_mb)
    failures = 0
    try:
        for check in (check_moves, check_wdl, check_fens):
            failures += check(args)
    finally:
        tablebase.close_tablebase()
    print("PASS" if failures == 0 else f"FAIL ({failures} mismatches)")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
