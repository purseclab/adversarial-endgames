#!/bin/bash
# Several draughts or xiangqi runs packed into one job per round (see job_pack.sh).
#
# Usage: scripts/slurm/game_pack.sh <draughts|xiangqi> <METHOD:SUFFIX> [<METHOD:SUFFIX> ...]
#   e.g. ADVEND_SLURM_QOS=normal scripts/slurm/game_pack.sh draughts NS:_r4 NS:_r5 SA:_r4 SA:_r5
#
# Environment (defaults in brackets):
#   NODES, PIECES, TB_CACHE_MB   passed to every run (see job_pack.sh)
#   ROUNDS      jobs                                       [draughts: 7, xiangqi: 10]
#   MEM         job memory; size it as runs x cache plus a few GB per run
#               [draughts: 50g, xiangqi: 170g]
#   PACK_NAME   job name                                   [<game>_pack]
# plus DRY_RUN (see common.sh). Runs always resume, so RESUME does not apply.
# Never pack a run whose name is also queued elsewhere: both would write to
# the same directories.

source "$(dirname "$0")/common.sh"

GAME="${1:?usage: $0 <draughts|xiangqi> <METHOD:SUFFIX>...}"
shift
[ $# -gt 0 ] || { echo "usage: $0 <draughts|xiangqi> <METHOD:SUFFIX>..." >&2; exit 1; }
game_label "$GAME" > /dev/null
for spec in "$@"; do method_args "${spec%%:*}"; done   # reject unknown methods before submitting

if [ "$GAME" = draughts ]; then rounds=7; mem=50g; else rounds=10; mem=170g; fi
rounds="${ROUNDS:-$rounds}"
name="${PACK_NAME:-${GAME}_pack}"

job_id=$(submit --array "1-${rounds}%1" --job-name "$name" --output "logs/${name}_p%a.out" \
                --mem "${MEM:-$mem}" --export ALL "$SLURM_DIR/job_pack.sh" "$GAME" "$@")
echo "queued ${name}: ${rounds} rounds of $*, job ${job_id}"
echo "per-run logs: logs/<run name>_pack.out"
