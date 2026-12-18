#!/bin/bash
# Baseline runs on chess (python -m adversarial_endgames.chess.baselines.<method>).
#
# Environment (defaults in brackets):
#   METHODS     method labels from methods.sh            [MCMC SA RRHC_stoch TS EA]
#   ENGINES     engines under test, by name in engines/  [Stockfish Winter Floyd]
#   NODES       node budgets                              [400 800 1600 3200 6400]
#   PIECES      piece counts                              [5]
#   REPS        replicates: "base" and/or suffixes        [base]
#   ROUNDS      jobs per run                              [7]
# plus DRY_RUN and RESUME (see common.sh).
#
# Run names: <METHOD>_<engine>_n<nodes>_<pieces>, except Metropolis-Hastings,
# which keeps the name of the paper's runs: <engine>_n<nodes>_<pieces>_mcmc_transform.
# The paper's Stockfish RRHC runs are named RRHC_stoch_v2 (METHODS=RRHC_stoch_v2,
# the same method): the original Stockfish RRHC_stoch runs predate a fix to the
# acceptance rule.
#
# Examples:
#   METHODS=MCMC REPS="_r2 _r3" NODES=6400 scripts/slurm/chess_baselines.sh
#   METHODS=RRHC_stoch_v2 ENGINES=Stockfish NODES="400 1600 6400" PIECES="5 6" scripts/slurm/chess_baselines.sh

source "$(dirname "$0")/common.sh"

METHODS="${METHODS:-MCMC SA RRHC_stoch TS EA}"
ENGINES="${ENGINES:-Stockfish Winter Floyd}"
NODES="${NODES:-400 800 1600 3200 6400}"
PIECES="${PIECES:-5}"
REPS="${REPS:-base}"

for method in $METHODS; do
  method_args "$method"
  if [ "$method" = MCMC ]; then template='{engine}_n{nodes}_{pieces}_mcmc_transform'
  else template='{method}_{engine}_n{nodes}_{pieces}'; fi
  for engine in $ENGINES; do
    check_engine "$engine"
    for nodes in $NODES; do
      for pieces in $PIECES; do
        for rep in $REPS; do
          name="$(expand "$template" "$engine" "$nodes" "$pieces" "$method")$(suffix_of "$rep")"
          queue "$name" 7 "$(checkpoint_dir "${engine}_us__move_n${nodes}_${pieces}" "$name")" -- \
              "adversarial_endgames.chess.${METHOD_MODULE}" --name "$name" --engine "$engine" --nodes "$nodes" \
              --num-pieces "$pieces" "${RUN_ARGS[@]}" "${METHOD_ARGS[@]}"
        done
      done
    done
  done
done
summary
