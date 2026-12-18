#!/bin/bash
# Neighbor-density measurement on chess (python -m adversarial_endgames.chess.density): for
# MAX_POINTS regular and MAX_POINTS adversarial positions, the share of
# adversarial positions among up to 1000 of their neighbors.
#
# Environment (defaults in brackets):
#   ENGINES     engines under test, by name in engines/  [Stockfish Floyd Winter Monty]
#   NODES       node budgets                              [400 800 1600 3200 6400]
#   PIECES      piece counts                              [6 5]
#   MAX_POINTS  points per file                           [800]
#   ROUNDS      jobs per setting; a setting that reaches MAX_POINTS exits at once  [12]
#   MEM         job memory                                [50g]
# plus DRY_RUN and RESUME (see common.sh). Output: density/<engine>_us__move_n<nodes>_<pieces>/.

source "$(dirname "$0")/common.sh"

ENGINES="${ENGINES:-Stockfish Floyd Winter Monty}"
NODES="${NODES:-400 800 1600 3200 6400}"
PIECES="${PIECES:-6 5}"
MAX_POINTS="${MAX_POINTS:-800}"

for engine in $ENGINES; do
  check_engine "$engine"
  for nodes in $NODES; do
    for pieces in $PIECES; do
      queue "${engine}_n${nodes}_${pieces}_densityV2" 12 \
          "$OUTPUT_ROOT/density/${engine}_us__move_n${nodes}_${pieces}/regular_densities.csv" \
          --mem "${MEM:-50g}" --cpus-per-task 8 -- \
          adversarial_endgames.chess.density --engine "$engine" --nodes "$nodes" --num-pieces "$pieces" --max-points "$MAX_POINTS"
    done
  done
done
summary
