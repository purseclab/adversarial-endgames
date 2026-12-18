#!/bin/bash
# Set up the international draughts assets:
#   1. Scan 3.1 (engine under test, Hub protocol, supports node limits)
#   2. Kingsrow WLD endgame database v2 (oracle, 2-7 pieces by default)
#   3. egdb_intl (open-source C++ probing library for the Kingsrow DB), and
#      tools/egdb_probe built against it (the oracle server the Python code talks to)
#
# Usage:  scripts/setup/setup_draughts.sh [install_root]
#         (default: $ADVEND_DRAUGHTS_ROOT, else ~/draughts; the code looks there by default)
# On a cluster, run it on a login/data-transfer node for the downloads; the compiles are small.
#
# Prerequisites (adjust module names via `module spider <name>`):
#   module load gcc cmake        # g++ >= 4.8 (C++14 for Scan), cmake for egdb_intl
#   7z extractor: `module load p7zip` or `conda install -c conda-forge p7zip`
#
# Add the 8-piece DB (extra 36.5 GB download, ~56 GB installed total) with:
#   WITH_8PC=1 scripts/setup/setup_draughts.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="${1:-${ADVEND_DRAUGHTS_ROOT:-$HOME/draughts}}"
mkdir -p "$ROOT"
cd "$ROOT"

# ---------------------------------------------------------------- 1. Scan 3.1
# scan_31.zip (33 MB): source + eval weights. bb.zip (706 MB): Scan's own
# 2-6 piece bitbases for the normal variant (used by the engine's search;
# NOT our oracle).
wget -c https://hjetten.home.xs4all.nl/scan/scan_31.zip
wget -c https://hjetten.home.xs4all.nl/scan/bb.zip
mkdir -p scan31
unzip -oq scan_31.zip -d scan31
# Zip layout: data/, scan.ini, prebuilt binaries, src/Makefile (capital M).
SCAN_DIR="$(dirname "$(find "$ROOT/scan31" -iname makefile -path '*src*' | head -1)")"
if [ ! -f "$SCAN_DIR/Makefile" ] && [ ! -f "$SCAN_DIR/makefile" ]; then
  echo "ERROR: could not locate Scan's src/Makefile under $ROOT/scan31" >&2
  exit 1
fi
echo "Scan source in: $SCAN_DIR"

# Makefile targets clang++ on Mac but is GCC/Linux compatible; override CXX.
make -C "$SCAN_DIR" CXX=g++ -j4
# Binary lands next to the source or in the parent dir; find it:
SCAN_BIN="$(find "$ROOT/scan31" -name scan -type f -executable | head -1)"
echo "Scan binary: $SCAN_BIN"

# Install engine bitbases into Scan's data dir (sibling of src/, holds eval):
SCAN_HOME="$(dirname "$SCAN_DIR")"
unzip -oq bb.zip -d "$SCAN_HOME/data"
# Verify data layout: Scan expects data/eval and data/bb/... relative to CWD.
ls "$SCAN_HOME/data" | head

# Smoke test: hub handshake (should print id/param lines then "ready").
( cd "$SCAN_HOME" && printf 'hub\nquit\n' | "$SCAN_BIN" hub ) | head -20

# ------------------------------------------- 2. Kingsrow WLD database (v2)
# Direct HTTP mirror of the v2 DB on the Internet Archive (wget-friendly;
# the official edgilbert.org links are Mega folders, painful headless).
# Sizes: 4pc 0.8M, 5pc 23M, 6pc 681M, 7pc 2.7G, 8pc 36.5G (7z-compressed).
mkdir -p kingsrow_wld && cd kingsrow_wld
for n in 4 5 6 7; do
  wget -c "https://archive.org/download/wld_database/wld_database_${n}.7z"
done
if [ "${WITH_8PC:-0}" = "1" ]; then
  wget -c "https://archive.org/download/wld_database/wld_database_8.7z"
fi

DB_DIR="$ROOT/kingsrow_wld/wld_database"
mkdir -p "$DB_DIR"
for f in wld_database_*.7z; do
  7za x -y -o"$DB_DIR" "$f"
done
cd "$ROOT"
du -sh "$DB_DIR"

# -------------------------------------------------------------- 3. egdb_intl
# Open-source (BSL-1.0) C++ probing library for the Kingsrow DB.
git clone https://github.com/eygilbert/egdb_intl.git || true
# Upstream CMakeLists references subprojects (egdb_query, egdb_test,
# lock_test) that were never committed; drop them, keeping only example/.
sed -i '/egdb_query\|egdb_test\|lock_test/d' egdb_intl/CMakeLists.txt
# Point the example self-test's hardcoded Windows DB path at our DB:
sed -i "s|#define DB_PATH.*|#define DB_PATH \"$DB_DIR\"|" egdb_intl/example/main.cpp
mkdir -p egdb_intl/build && cd egdb_intl/build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j4
# Verify the database: probes ~80 known positions and checks WLD values.
./example.main
cd "$ROOT"

# ------------------------------------------------------------- 4. egdb_probe
"$REPO_ROOT/tools/build_egdb_probe.sh" "$ROOT/egdb_intl"

echo
echo "Done. Asset paths (the defaults when ADVEND_DRAUGHTS_ROOT=$ROOT):"
echo "  SCAN_HOME (cwd for launching scan): $SCAN_HOME"
echo "  SCAN_BIN:                           $SCAN_BIN"
echo "  Kingsrow WLD DB:                    $DB_DIR"
echo "  egdb_intl build:                    $ROOT/egdb_intl/build"
echo "  egdb_probe:                         $REPO_ROOT/tools/egdb_probe"
