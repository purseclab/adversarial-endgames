#!/bin/bash
# Neighbor-density measurement on draughts or xiangqi (python -m adversarial_endgames.<game>.density).
#
# Usage: scripts/slurm/game_density.sh <draughts|xiangqi>
#
# Environment (defaults in brackets):
#   NODES       node budgets                               [400 800 1600 3200 6400]
#   PIECES      piece counts                               [draughts: 4 5 6 7, xiangqi: 4 5 6]
#   MAX_POINTS  points per file                            [800]
#   ROUNDS      jobs per setting; a setting that reaches MAX_POINTS exits at once  [12]
#   MEM         job memory                                 [50g]
# plus DRY_RUN and RESUME (see common.sh). Output: density/<setting>/.

source "$(dirname "$0")/common.sh"

GAME="${1:?usage: $0 <draughts|xiangqi>}"
label="$(game_label "$GAME")"
NODES="${NODES:-400 800 1600 3200 6400}"
if [ "$GAME" = draughts ]; then PIECES="${PIECES:-4 5 6 7}"; else PIECES="${PIECES:-4 5 6}"; fi
MAX_POINTS="${MAX_POINTS:-800}"

for nodes in $NODES; do
  for pieces in $PIECES; do
    setting="$(game_setting "$GAME" "$nodes" "$pieces")"
    queue "${label}_n${nodes}_${pieces}_densityV1" 12 "$OUTPUT_ROOT/density/${setting}/regular_densities.csv" \
        --mem "${MEM:-50g}" --cpus-per-task 8 -- \
        "adversarial_endgames.${GAME}.density" --nodes "$nodes" --num-pieces "$pieces" --max-points "$MAX_POINTS" \
        --tablebase-cache-mb "$(game_cache_mb "$GAME" "$pieces")"
  done
done
summary
