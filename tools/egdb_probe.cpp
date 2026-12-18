// Long-running WLD probe server around egdb_intl (Kingsrow international
// draughts endgame database driver).
//
// Usage:   egdb_probe <db_path> <maxpieces> <cache_mb>
// Startup: prints driver messages to stderr, then "ready" on stdout.
// Request: one line "<black_hex> <white_hex> <king_hex> <b|w>"
//          bitboards use the egdb layout: bit i-1 for square i, with ghost
//          bits 10, 21, 32, 43 skipped (see egdb/egdb_intl.h).
// Reply:   one line with the raw WLD_VALUE integer:
//          -2 subdb unavailable, 0 unknown, 1 win, 2 loss, 3 draw
//          (value is from the perspective of the side to move).
// "quit" or EOF terminates.
//
// The caller must not send a raw request for a position where the side to
// move has a capture; those values are excluded from the v2 database and the
// result would be garbage.
//
// Two further requests resolve such positions natively, with a built-in move
// generator, instead of leaving the search to the (slow) Python side:
//
//   "wdl <black_hex> <white_hex> <king_hex> <b|w> <unknown_budget>"
//       Port of draughts_utils.tb_probe_wdl: resolves forced captures and
//       database "unknown" values by negamax over the children. Reply is
//       2 (win), 0 (draw), -2 (loss) for the side to move, or "none".
//   "moves <black_hex> <white_hex> <king_hex> <b|w>"
//       Reply "<c|q> <n>" (captures or quiet moves, successor count) followed
//       by n " <black_hex>,<white_hex>,<king_hex>" tokens on the same line:
//       the distinct positions after each legal move. Used to cross-check
//       the move generator against pydraughts.

#include "egdb/egdb_intl.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace egdb_interface;

static void print_msgs(char const *msg) {
    std::fprintf(stderr, "%s", msg);
}


// ------------------------------------------------------------ move generator
//
// International (FMJD 10x10) rules: men step forward and capture in all four
// directions; kings fly. Captures are forced, the sequence capturing the most
// pieces must be chosen, captured pieces stay on the board until the move
// ends (they block, and cannot be jumped twice), and a man is crowned only if
// it ends its move on the far row.

namespace {

enum { EMPTY = 0, WMAN = 1, WKING = 2, BMAN = 3, BKING = 4 };
const int WDL_NONE = 99;

struct Position {
    signed char sq[50];     // squares 1..50 at index 0..49
    int white_to_move;
    bool operator==(const Position &o) const {
        return white_to_move == o.white_to_move && std::memcmp(sq, o.sq, 50) == 0;
    }
};

inline bool is_white(int p) { return p == WMAN || p == WKING; }
inline bool is_black(int p) { return p == BMAN || p == BKING; }
inline bool is_king(int p) { return p == WKING || p == BKING; }

// Square index 0..49 <-> board coordinates. Row y = idx / 5 (square 1 is in
// row 0); dark squares sit on odd columns in even rows and even columns in
// odd rows. Returns -1 off the board.
inline int sq_x(int idx) { return 2 * (idx % 5) + ((idx / 5) % 2 == 0 ? 1 : 0); }
inline int sq_y(int idx) { return idx / 5; }
inline int sq_at(int x, int y) {
    if (x < 0 || x > 9 || y < 0 || y > 9) return -1;
    return y * 5 + x / 2;
}

inline int egdb_bit(int idx) { return idx + idx / 10; }  // ghost bits skipped

const int DX[4] = {-1, 1, -1, 1};
const int DY[4] = {-1, -1, 1, 1};

struct MoveList {
    std::vector<Position> next;  // distinct successor positions
    bool captures;
};

struct CaptureSearch {
    Position pos;          // moving piece lifted off its origin square
    int piece;
    bool taken[50];
    int taken_list[20];
    int best;              // largest capture count seen so far
    std::vector<Position> *out;

    void record(int idx, int count) {
        if (count < best) return;
        if (count > best) { best = count; out->clear(); }
        Position p = pos;
        for (int i = 0; i < count; ++i) p.sq[taken_list[i]] = EMPTY;
        int placed = piece;
        if (piece == WMAN && sq_y(idx) == 0) placed = WKING;
        if (piece == BMAN && sq_y(idx) == 9) placed = BKING;
        p.sq[idx] = (signed char)placed;
        p.white_to_move = !pos.white_to_move;
        for (size_t i = 0; i < out->size(); ++i)
            if ((*out)[i] == p) return;
        out->push_back(p);
    }

    bool enemy(int idx) const {
        int p = pos.sq[idx];
        return is_white(piece) ? is_black(p) : is_white(p);
    }

    void search(int idx, int count) {
        int x = sq_x(idx), y = sq_y(idx);
        if (count > 0) record(idx, count);
        for (int d = 0; d < 4; ++d) {
            int victim = -1;
            if (is_king(piece)) {
                int cx = x + DX[d], cy = y + DY[d];
                int cur;
                while ((cur = sq_at(cx, cy)) >= 0 && pos.sq[cur] == EMPTY) {
                    cx += DX[d]; cy += DY[d];
                }
                if (cur < 0 || taken[cur] || !enemy(cur)) continue;
                victim = cur;
                cx += DX[d]; cy += DY[d];
                int land;
                while ((land = sq_at(cx, cy)) >= 0 && pos.sq[land] == EMPTY) {
                    taken[victim] = true; taken_list[count] = victim;
                    search(land, count + 1);
                    taken[victim] = false;
                    cx += DX[d]; cy += DY[d];
                }
            } else {
                victim = sq_at(x + DX[d], y + DY[d]);
                int land = sq_at(x + 2 * DX[d], y + 2 * DY[d]);
                if (victim < 0 || land < 0) continue;
                if (taken[victim] || !enemy(victim) || pos.sq[land] != EMPTY) continue;
                taken[victim] = true; taken_list[count] = victim;
                search(land, count + 1);
                taken[victim] = false;
            }
        }
    }
};

void generate(const Position &pos, MoveList &ml) {
    ml.next.clear();
    ml.captures = false;

    CaptureSearch cs;
    cs.best = 1;
    cs.out = &ml.next;
    for (int idx = 0; idx < 50; ++idx) {
        int p = pos.sq[idx];
        if (p == EMPTY || is_white(p) != (pos.white_to_move != 0)) continue;
        cs.pos = pos;
        cs.pos.sq[idx] = EMPTY;
        cs.piece = p;
        std::memset(cs.taken, 0, sizeof(cs.taken));
        cs.search(idx, 0);
    }
    if (!ml.next.empty()) { ml.captures = true; return; }

    for (int idx = 0; idx < 50; ++idx) {
        int p = pos.sq[idx];
        if (p == EMPTY || is_white(p) != (pos.white_to_move != 0)) continue;
        int x = sq_x(idx), y = sq_y(idx);
        for (int d = 0; d < 4; ++d) {
            if (p == WMAN && DY[d] != -1) continue;
            if (p == BMAN && DY[d] != 1) continue;
            int cx = x + DX[d], cy = y + DY[d];
            int to;
            while ((to = sq_at(cx, cy)) >= 0 && pos.sq[to] == EMPTY) {
                Position q = pos;
                q.sq[idx] = EMPTY;
                int placed = p;
                if (p == WMAN && cy == 0) placed = WKING;
                if (p == BMAN && cy == 9) placed = BKING;
                q.sq[to] = (signed char)placed;
                q.white_to_move = !pos.white_to_move;
                ml.next.push_back(q);
                if (!is_king(p)) break;
                cx += DX[d]; cy += DY[d];
            }
        }
    }
}

void to_egdb(const Position &pos, EGDB_POSITION &out) {
    out.black = out.white = out.king = 0;
    for (int idx = 0; idx < 50; ++idx) {
        int p = pos.sq[idx];
        if (p == EMPTY) continue;
        uint64_t bit = (uint64_t)1 << egdb_bit(idx);
        if (is_white(p)) out.white |= bit; else out.black |= bit;
        if (is_king(p)) out.king |= bit;
    }
}

bool from_egdb(uint64_t black, uint64_t white, uint64_t king, char color_c,
               Position &pos) {
    for (int idx = 0; idx < 50; ++idx) {
        uint64_t bit = (uint64_t)1 << egdb_bit(idx);
        bool k = (king & bit) != 0;
        if ((black & bit) && (white & bit)) return false;
        pos.sq[idx] = (white & bit) ? (k ? WKING : WMAN)
                    : (black & bit) ? (k ? BKING : BMAN) : EMPTY;
    }
    pos.white_to_move = (color_c == 'w' || color_c == 'W');
    return true;
}

// -------------------------------------------------------------------- oracle
//
// Line-for-line port of draughts_utils.tb_probe_wdl / _negamax_children; the
// two must stay in sync (src/test_draughts_native_oracle.py checks them
// against each other).

int probe_wdl(EGDB_DRIVER *handle, const Position &pos, int unknown_budget);

int negamax_children(EGDB_DRIVER *handle, const MoveList &ml, int unknown_budget) {
    int best = -2;
    bool saw_unknown = false;
    for (size_t i = 0; i < ml.next.size(); ++i) {
        int value = probe_wdl(handle, ml.next[i], unknown_budget);
        if (value == WDL_NONE) { saw_unknown = true; continue; }
        if (-value > best) best = -value;
        if (best == 2) return 2;
    }
    if (saw_unknown && best < 2) return WDL_NONE;
    return best;
}

int probe_wdl(EGDB_DRIVER *handle, const Position &pos, int unknown_budget) {
    MoveList ml;
    generate(pos, ml);
    if (ml.next.empty()) return -2;  // no pieces or no moves: side to move loses
    if (ml.captures) return negamax_children(handle, ml, unknown_budget);
    EGDB_POSITION ep;
    to_egdb(pos, ep);
    int raw = egdb_lookup(handle, &ep, pos.white_to_move ? EGDB_WHITE : EGDB_BLACK, 0);
    if (raw == EGDB_WIN) return 2;
    if (raw == EGDB_DRAW) return 0;
    if (raw == EGDB_LOSS) return -2;
    if (raw == EGDB_UNKNOWN && unknown_budget > 0)
        return negamax_children(handle, ml, unknown_budget - 1);
    return WDL_NONE;
}

}  // namespace

int main(int argc, char *argv[]) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <db_path> <maxpieces> <cache_mb>\n", argv[0]);
        return 1;
    }
    char const *db_path = argv[1];
    int maxpieces = std::atoi(argv[2]);
    int cache_mb = std::atoi(argv[3]);

    char options[64];
    std::snprintf(options, sizeof(options), "maxpieces=%d", maxpieces);
    EGDB_DRIVER *handle = egdb_open(options, cache_mb, db_path, print_msgs);
    if (!handle) {
        std::fprintf(stderr, "Cannot open egdb driver at %s\n", db_path);
        return 1;
    }

    std::printf("ready\n");
    std::fflush(stdout);

    char line[256];
    while (std::fgets(line, sizeof(line), stdin)) {
        if (std::strncmp(line, "quit", 4) == 0)
            break;
        uint64_t black, white, king;
        char color_c;
        if (std::strncmp(line, "wdl ", 4) == 0) {
            int budget;
            Position pos;
            if (std::sscanf(line + 4, "%" SCNx64 " %" SCNx64 " %" SCNx64 " %c %d",
                            &black, &white, &king, &color_c, &budget) != 5 ||
                !from_egdb(black, white, king, color_c, pos)) {
                std::printf("error parse\n");
                std::fflush(stdout);
                continue;
            }
            int value = probe_wdl(handle, pos, budget);
            if (value == WDL_NONE)
                std::printf("none\n");
            else
                std::printf("%d\n", value);
            std::fflush(stdout);
            continue;
        }
        if (std::strncmp(line, "moves ", 6) == 0) {
            Position pos;
            if (std::sscanf(line + 6, "%" SCNx64 " %" SCNx64 " %" SCNx64 " %c",
                            &black, &white, &king, &color_c) != 4 ||
                !from_egdb(black, white, king, color_c, pos)) {
                std::printf("error parse\n");
                std::fflush(stdout);
                continue;
            }
            MoveList ml;
            generate(pos, ml);
            std::printf("%c %zu", ml.captures ? 'c' : 'q', ml.next.size());
            for (size_t i = 0; i < ml.next.size(); ++i) {
                EGDB_POSITION ep;
                to_egdb(ml.next[i], ep);
                std::printf(" %" PRIx64 ",%" PRIx64 ",%" PRIx64,
                            (uint64_t)ep.black, (uint64_t)ep.white, (uint64_t)ep.king);
            }
            std::printf("\n");
            std::fflush(stdout);
            continue;
        }
        if (std::sscanf(line, "%" SCNx64 " %" SCNx64 " %" SCNx64 " %c",
                        &black, &white, &king, &color_c) != 4) {
            std::printf("error parse\n");
            std::fflush(stdout);
            continue;
        }
        EGDB_POSITION pos;
        pos.black = black;
        pos.white = white;
        pos.king = king;
        int color = (color_c == 'w' || color_c == 'W') ? EGDB_WHITE : EGDB_BLACK;
        int value = egdb_lookup(handle, &pos, color, 0);
        std::printf("%d\n", value);
        std::fflush(stdout);
    }

    egdb_close(handle);
    return 0;
}
