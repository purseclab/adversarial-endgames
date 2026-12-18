#!/bin/bash
# Build the egdb_probe WLD server against an egdb_intl checkout.
# Usage: tools/build_egdb_probe.sh [egdb_intl_root]   (default: ~/draughts/egdb_intl)
# scripts/setup/setup_draughts.sh runs this for you.
set -euo pipefail
cd "$(dirname "$0")"

EGDB_ROOT="${1:-$HOME/draughts/egdb_intl}"
if [ ! -f "$EGDB_ROOT/egdb/egdb_intl.h" ]; then
  echo "egdb_intl not found at $EGDB_ROOT (clone github.com/eygilbert/egdb_intl)" >&2
  exit 1
fi

# Same source set as egdb_intl's example target. libstdc++/libgcc are linked
# statically so the binary runs on compute nodes without the gcc module that
# built it.
g++ -O2 -std=c++11 -pthread -static-libstdc++ -static-libgcc -I"$EGDB_ROOT" \
    egdb_probe.cpp \
    "$EGDB_ROOT"/builddb/*.cpp \
    "$EGDB_ROOT"/egdb/*.cpp \
    "$EGDB_ROOT"/engine/*.cpp \
    "$EGDB_ROOT"/Huffman/*.cpp \
    "$EGDB_ROOT"/Re-pair/*.cpp \
    -o egdb_probe
echo "built: $(pwd)/egdb_probe"
