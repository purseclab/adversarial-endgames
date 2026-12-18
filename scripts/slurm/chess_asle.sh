#!/bin/bash
# AS-LE runs on chess (python -m adversarial_endgames.chess.asle).
#
# Environment (defaults in brackets):
#   ENGINES     engines under test, by name in engines/  [Stockfish Winter Floyd]
#   NODES       node budgets                              [400 800 1600 3200 6400]
#   PIECES      piece counts                              [5]
#   DISCOVERY   walk (the paper's runs) or uniform        [walk]
#   REPS        replicates: "base" and/or suffixes        [base]
#   NAME        run name template, {engine} {nodes} {pieces} filled in
#               [{engine}_n{nodes}_{pieces}_novel_mutate for walk,
#                {engine}_n{nodes}_{pieces}_novel_uniform for uniform]
#   ROUNDS      jobs per run                              [7]
# plus DRY_RUN and RESUME (see common.sh).
#
# Examples:
#   REPS="_r2 _r3" NODES=6400 scripts/slurm/chess_asle.sh       # replicates of the headline setting
#   DISCOVERY=uniform REPS="base _r2 _r3" PIECES="5 6" scripts/slurm/chess_asle.sh
#   ENGINES=Pinter NODES="400 1600 6400" PIECES="5 6" NAME='NS_{engine}_n{nodes}_{pieces}' \
#       scripts/slurm/chess_asle.sh                              # the Pinter runs

source "$(dirname "$0")/common.sh"

ENGINES="${ENGINES:-Stockfish Winter Floyd}"
NODES="${NODES:-400 800 1600 3200 6400}"
PIECES="${PIECES:-5}"
DISCOVERY="${DISCOVERY:-walk}"
REPS="${REPS:-base}"
if [ "$DISCOVERY" = walk ]; then default_name='{engine}_n{nodes}_{pieces}_novel_mutate'
else default_name='{engine}_n{nodes}_{pieces}_novel_uniform'; fi
NAME="${NAME:-$default_name}"

for engine in $ENGINES; do
  check_engine "$engine"
  for nodes in $NODES; do
    for pieces in $PIECES; do
      for rep in $REPS; do
        name="$(expand "$NAME" "$engine" "$nodes" "$pieces")$(suffix_of "$rep")"
        queue "$name" 7 "$(checkpoint_dir "${engine}_us__move_n${nodes}_${pieces}" "$name")" -- \
            adversarial_endgames.chess.asle --name "$name" --engine "$engine" --nodes "$nodes" --num-pieces "$pieces" \
            --budget "$BUDGET" --discovery "$DISCOVERY" "${RUN_ARGS[@]}"
      done
    done
  done
done
summary
