#!/bin/bash
# Tablebase-free AS-LE on chess (python -m adversarial_endgames.chess.asle_no_tb): the
# engine's mistakes are judged by a deeper search of the same engine instead of
# Syzygy. Syzygy is used only to log precision/recall; VALIDATE=0 runs
# without it.
#
# The budget pairs separate self-consistency errors (player == oracle) from
# depth-limited errors (oracle >> player). Each step costs one player search
# plus ~|legal moves| oracle searches, so throughput is ~20-25x lower than
# AS-LE at equal node counts.
#
# Environment (defaults in brackets):
#   ENGINE        engine under test                       [Stockfish]
#   BUDGET_PAIRS  "player,oracle" node pairs              [400,400 400,6400 6400,6400]
#   PIECES        piece counts                            [5 6]
#   MULTIPV       1 = score root moves with one MultiPV search instead of one
#                 search per move (budgets then not directly comparable)  [unset]
#   VALIDATE      0 = no Syzygy at all (no precision/recall logging)  [1]
#   ROUNDS        jobs per run                            [7]
# plus DRY_RUN and RESUME (see common.sh).
# Run names: NSNT_<engine>_p<player>_o<oracle>[_mpv]_<pieces>.

source "$(dirname "$0")/common.sh"

ENGINE="${ENGINE:-Stockfish}"
BUDGET_PAIRS="${BUDGET_PAIRS:-400,400 400,6400 6400,6400}"
PIECES="${PIECES:-5 6}"

# Centipawn thresholds (parent mover's perspective), calibrated against Syzygy
# on 5-piece positions: win >= +150 with a -100..+100 draw band gave the best
# precision/recall tradeoff.
THRESHOLDS=(--centipawn-win 150 --centipawn-draw-low -100 --centipawn-draw-high 100 --centipawn-loss -150)

mpv_tag=""
mpv_args=()
if [ -n "${MULTIPV:-}" ]; then mpv_tag="_mpv"; mpv_args=(--multipv); fi
validate_args=()
[ "${VALIDATE:-1}" = 0 ] && validate_args=(--no-validate)

for pair in $BUDGET_PAIRS; do
  player="${pair%,*}"
  oracle="${pair#*,}"
  for pieces in $PIECES; do
    name="NSNT_${ENGINE}_p${player}_o${oracle}${mpv_tag}_${pieces}"
    setting="${ENGINE}_no_tb__p${player}_o${oracle}${mpv_tag}_${pieces}"
    queue "$name" 7 "$(checkpoint_dir "$setting" "$name")" -- \
        adversarial_endgames.chess.asle_no_tb --name "$name" --engine "$ENGINE" \
        --player-nodes "$player" --oracle-nodes "$oracle" --num-pieces "$pieces" \
        --budget "$BUDGET" --discovery walk "${RUN_ARGS[@]}" "${THRESHOLDS[@]}" "${mpv_args[@]}" "${validate_args[@]}"
  done
done
summary
