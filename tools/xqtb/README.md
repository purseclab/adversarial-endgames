# xqtb — xiangqi endgame tablebase probe server

`xqtb_probe` answers WLD/DTC queries against the chessdb.cn xiangqi endgame
tablebases (rsync://ftp.chessdb.cn/ftp/pub/EGTB_DTC/), which are generated
with full perpetual check/chase rule handling
(github.com/noobpwnftw/xiangqitb).

Provenance: `xiangqi.h`, `xiangqi.cpp`, `piece_set.{h,cpp}`, `LZMA/`, and
`GROUP.dat` are vendored from github.com/noobpwnftw/chessdb
(`extensions/ccegtbprobe` and `extensions/ccboard`), shared by the author
for this project. Local modifications: `group_init()` takes the GROUP.dat
path as a parameter (upstream hardcodes /home/apache/GROUP.dat), and
`xqtb_probe.cpp` replaces the upstream PHP extension glue
(`ccegtbprobe.cpp`) with a stdin/stdout server; the probing logic itself is
unchanged upstream code.

Build:   ./build_xqtb_probe.sh
Usage:   xqtb_probe <dtc_dir> <group_dat_path> [cache_mb]
         then one FEN per line on stdin; see xqtb_probe.cpp header for the
         reply format. Scores: sign = win/draw/loss for the side to move.
