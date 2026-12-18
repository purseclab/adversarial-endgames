#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
# One search process: `python -m <module> [args...]`. Submitted by the launchers
# (see common.sh), which run from the repository root and may override the
# resources above with sbatch options.

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="$SLURM_SUBMIT_DIR"
set -a
source scripts/slurm/site.env
set +a
eval "$ADVEND_ACTIVATE"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "$(date '+%F %T') on $(hostname): python -m $*"
exec python -u -m "$@"
