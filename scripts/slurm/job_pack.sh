#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=50g
# Several draughts or xiangqi runs side by side inside one job; submitted by game_pack.sh.
#
# The runs never use the GPU and each needs about one core (Python, the engine
# and the probe take turns). On a cluster that makes every job request a GPU,
# packing is how several runs share one GPU allocation.
#
# Usage: job_pack.sh <draughts|xiangqi> <METHOD:SUFFIX> [<METHOD:SUFFIX> ...]
#   METHOD  a label from methods.sh (NS NSU SA RRHC_stoch RRHC_steep TS EA US MCMC)
#   SUFFIX  replicate suffix appended to the run name (e.g. _r4); may be empty
# Environment: NODES (default 6400), PIECES (default 7 for draughts, 6 for
# xiangqi), TB_CACHE_MB (default from methods.sh; each run has its own probe
# and cache, so size --mem as runs x cache plus a few GB per run).
#
# Every run is started with --resume, so the same job serves every round, and
# a run that has used its budget exits immediately. Never pack a run whose
# name is also queued elsewhere: both would write to the same directories.
# Each run logs to logs/<run name>_pack.out.

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="$SLURM_SUBMIT_DIR"
set -a
source scripts/slurm/site.env
set +a
source scripts/slurm/methods.sh
eval "$ADVEND_ACTIVATE"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

GAME="$1"
shift
label="$(game_label "$GAME")"
NODES="${NODES:-6400}"
if [ "$GAME" = draughts ]; then PIECES="${PIECES:-7}"; else PIECES="${PIECES:-6}"; fi
TB_CACHE_MB="${TB_CACHE_MB:-$(game_cache_mb "$GAME" "$PIECES")}"
mkdir -p logs

for spec in "$@"
do
  method="${spec%%:*}"
  suffix="${spec#*:}"
  name="${method}_${label}_n${NODES}_${PIECES}${suffix}"
  method_args "$method"
  echo "starting $name"
  python -u -m "adversarial_endgames.${GAME}.${METHOD_MODULE}" \
         --name "$name" --nodes "$NODES" --num-pieces "$PIECES" \
         --tablebase-cache-mb "$TB_CACHE_MB" "${RUN_ARGS[@]}" "${METHOD_ARGS[@]}" --resume \
         >> "logs/${name}_pack.out" 2>&1 &
done

wait
echo "all runs in this job have exited"
