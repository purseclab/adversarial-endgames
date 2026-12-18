#!/bin/bash
# AS-LE and baseline runs on draughts or xiangqi, one job array per run.
#
# Usage: scripts/slurm/game_runs.sh <draughts|xiangqi>
#
# Environment (defaults in brackets):
#   METHODS     method labels from methods.sh             [NS SA RRHC_stoch RRHC_steep TS EA US MCMC]
#   NODES       node budgets                               [6400]
#   PIECES      piece counts                               [draughts: 5 6 7, xiangqi: 4 5 6]
#   REPS        replicates: "base" and/or suffixes         [base]
#   ROUNDS      jobs per run                               [draughts: 7, xiangqi: 10]
#   MEM         job memory                                 [50g]
# plus DRY_RUN and RESUME (see common.sh).
# Run names: <METHOD>_draughts_Scan_n<nodes>_<pieces> / <METHOD>_xiangqi_Pikafish_n<nodes>_<pieces>.
#
# Xiangqi gets more rounds: a step costs ~25 ms (Pikafish's state reset
# dominates), and at 6 pieces each adversarial position adds a neighbor
# expansion of a few hundred ms, ~34 h in all for AS-LE. Spare rounds exit
# within seconds.
#
# Examples:
#   METHODS=NS NODES="400 1600 6400" scripts/slurm/game_runs.sh draughts
#   METHODS=NSU REPS="base _r2 _r3" PIECES="5 6" scripts/slurm/game_runs.sh xiangqi

source "$(dirname "$0")/common.sh"

GAME="${1:?usage: $0 <draughts|xiangqi>}"
label="$(game_label "$GAME")"
METHODS="${METHODS:-NS SA RRHC_stoch RRHC_steep TS EA US MCMC}"
NODES="${NODES:-6400}"
if [ "$GAME" = draughts ]; then
  PIECES="${PIECES:-5 6 7}"; rounds=7
else
  PIECES="${PIECES:-4 5 6}"; rounds=10
fi
REPS="${REPS:-base}"

for method in $METHODS; do
  method_args "$method"
  for nodes in $NODES; do
    for pieces in $PIECES; do
      for rep in $REPS; do
        name="${method}_${label}_n${nodes}_${pieces}$(suffix_of "$rep")"
        queue "$name" "$rounds" "$(checkpoint_dir "$(game_setting "$GAME" "$nodes" "$pieces")" "$name")" \
            --mem "${MEM:-50g}" --cpus-per-task 8 -- \
            "adversarial_endgames.${GAME}.${METHOD_MODULE}" --name "$name" --nodes "$nodes" --num-pieces "$pieces" \
            --tablebase-cache-mb "$(game_cache_mb "$GAME" "$pieces")" "${RUN_ARGS[@]}" "${METHOD_ARGS[@]}"
      done
    done
  done
done
summary
