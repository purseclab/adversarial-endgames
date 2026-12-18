#!/bin/bash
# Build the xiangqi EGTB probe server (see tools/xqtb/README.md).
set -euo pipefail
cd "$(dirname "$0")/xqtb"

g++ -O2 -std=c++14 -pthread -static-libstdc++ -static-libgcc \
    xqtb_probe.cpp xiangqi.cpp piece_set.cpp \
    LZMA/Alloc.c LZMA/CpuArch.c LZMA/LzFind.c LZMA/LzmaDec.c \
    LZMA/LzmaEnc.c LZMA/LzmaLib.c \
    -o ../xqtb_probe
echo "built: $(cd .. && pwd)/xqtb_probe"
