#!/bin/bash
# AS-LE ablations on chess: the transform-probability sweep (--transform-prob)
# and the restart sweep (--restart-after). Every point keeps the paper's
# random-walk discovery step, so it is comparable to the main runs; the
# default operating point (transform-prob 0.1, restart-after 0) is the tp0.1
# point of the transform sweep.
#
# Environment (defaults in brackets):
#   ENGINE           engine under test                    [Stockfish]
#   NODES            node budgets                         [6400]
#   PIECES           piece counts                         [5]
#   REPS             replicate indices                    [1]
#   TRANSFORM_PROBS  transform sweep (0.0 = relocation only) [0.0 0.05 0.1 0.25 0.5]
#   RESTART_AFTERS   restart sweep                        [1024]
#   ROUNDS           jobs per run                         [5]
# plus DRY_RUN and RESUME (see common.sh).
# Run names: ABL_<tp|ra><value>_<engine>_n<nodes>_<pieces>_r<rep>.

source "$(dirname "$0")/common.sh"

ENGINE="${ENGINE:-Stockfish}"
NODES="${NODES:-6400}"
PIECES="${PIECES:-5}"
REPS="${REPS:-1}"
TRANSFORM_PROBS="${TRANSFORM_PROBS:-0.0 0.05 0.1 0.25 0.5}"
RESTART_AFTERS="${RESTART_AFTERS:-1024}"

# queue_point <tag> [asle args...]
queue_point () {
  local tag="$1" nodes pieces rep name
  shift
  for nodes in $NODES; do
    for pieces in $PIECES; do
      for rep in $REPS; do
        name="ABL_${tag}_${ENGINE}_n${nodes}_${pieces}_r${rep}"
        queue "$name" 5 "$(checkpoint_dir "${ENGINE}_us__move_n${nodes}_${pieces}" "$name")" -- \
            adversarial_endgames.chess.asle --name "$name" --engine "$ENGINE" --nodes "$nodes" --num-pieces "$pieces" \
            --budget "$BUDGET" --discovery walk "${RUN_ARGS[@]}" "$@"
      done
    done
  done
}

for tp in $TRANSFORM_PROBS; do queue_point "tp${tp}" --transform-prob "$tp"; done
for ra in $RESTART_AFTERS; do queue_point "ra${ra}" --restart-after "$ra"; done
summary
