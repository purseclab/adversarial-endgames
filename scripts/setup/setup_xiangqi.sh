#!/bin/bash
# Set up the xiangqi assets:
#   1. chessdb.cn DTC endgame tablebases, <=6 pieces (~22 GB)
#   2. Pikafish (engine under test, UCI) + NNUE net
#   3. xqtb_probe (oracle probe server; sources vendored in tools/xqtb/)
#
# Usage:  scripts/setup/setup_xiangqi.sh [install_root]
#         (default: $ADVEND_XIANGQI_ROOT, else ~/xiangqi; the code looks there by default)
# On a cluster, run it on a login/data-transfer node.
#
# Prerequisites: g++ >= 9 (Pikafish is C++17; on a cluster e.g. `module load gcc`)
#                pyffish (in requirements.txt)
# Raise MAX_PIECES to 7 only if ~1 TB of scratch is available.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="${1:-${ADVEND_XIANGQI_ROOT:-$HOME/xiangqi}}"
MAX_PIECES="${MAX_PIECES:-6}"
mkdir -p "$ROOT"
cd "$ROOT"

# ------------------------------------------------- 1. DTC tablebases (rsync)
# NOTE: some cluster firewalls block ftp.chessdb.cn (ports 873 and 21). The
# tablebases must then be pre-staged from a machine that can reach the server:
#   rsync -avP ~/xiangqi/EGTB_DTC/ <user>@<cluster>:<install_root>/EGTB_DTC/
# If EGTB_DTC already contains files, the download step is skipped.
if [ -d EGTB_DTC ] && [ -n "$(ls EGTB_DTC 2>/dev/null | head -1)" ]; then
  echo "EGTB_DTC already populated ($(ls EGTB_DTC | wc -l) files) — skipping download."
else
# File names encode the material (e.g. KRKAABB.lzdtc); name length = total
# piece count, so filter the server listing to <= MAX_PIECES.
echo "Listing EGTB_DTC (this can take a few minutes)..."
rsync --timeout=120 --list-only rsync://ftp.chessdb.cn/ftp/pub/EGTB_DTC/ \
  | awk -v maxp="$MAX_PIECES" \
      '$1 ~ /^-/ {name=$5; base=name; sub(/\.lzdtc$/,"",base); if (length(base) <= maxp) print name}' \
  > dtc_files.txt
echo "$(wc -l < dtc_files.txt) files selected (<= $MAX_PIECES pieces)"

mkdir -p EGTB_DTC
rsync -a --timeout=120 --info=progress2 --files-from=dtc_files.txt \
      rsync://ftp.chessdb.cn/ftp/pub/EGTB_DTC/ EGTB_DTC/
fi
du -sh EGTB_DTC

# ------------------------------------------------------------- 2. Pikafish
if [ ! -d Pikafish ]; then
  git clone --depth 1 https://github.com/official-pikafish/Pikafish.git
fi
# x86-64-avx2 runs on all recent cluster CPUs; use ARCH=native at your own risk.
make -C Pikafish/src -j8 build ARCH=x86-64-avx2
make -C Pikafish/src net
printf 'uci\nquit\n' | ./Pikafish/src/pikafish | grep -m1 "id name"

# ------------------------------------------------------------ 3. xqtb_probe
"$REPO_ROOT/tools/build_xqtb_probe.sh"

# Smoke test: K+R vs K must be a win (score 29998 to move).
printf '3k5/9/9/9/9/9/9/9/9/R3K4 w\nquit\n' \
  | "$REPO_ROOT/tools/xqtb_probe" "$ROOT/EGTB_DTC" "$REPO_ROOT/tools/xqtb/GROUP.dat" 512 \
  | head -2

echo
echo "Done. Asset paths (the defaults when ADVEND_XIANGQI_ROOT=$ROOT):"
echo "  Pikafish:  $ROOT/Pikafish/src/pikafish"
echo "  DTC dir:   $ROOT/EGTB_DTC"
echo "  GROUP.dat: $REPO_ROOT/tools/xqtb/GROUP.dat"
