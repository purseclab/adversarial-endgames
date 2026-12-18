# Shared setup and helpers for the SLURM launchers (sourced, not run).
#
# Launchers queue each run as one SLURM job array of ROUNDS tasks that run one
# after another (--array=1-ROUNDS%1). Every task passes --resume, which
# continues from the run's checkpoint if there is one and starts fresh
# otherwise; a run that has already used its budget exits within seconds, so
# spare rounds cost nothing. `scancel <array job id>` stops the whole run.
#
# Environment understood by every launcher:
#   DRY_RUN=1   print the sbatch commands instead of submitting them
#   RESUME=1    also queue runs that already have a checkpoint (they continue
#               from it); without it such runs are skipped, so a launcher can
#               never restart or overwrite an existing run
#   ROUNDS=N    override the number of rounds (jobs) per run

set -euo pipefail

SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SLURM_DIR/../.." && pwd)"
if [ ! -f "$SLURM_DIR/site.env" ]; then
  echo "Missing $SLURM_DIR/site.env: copy site.env.example there and edit it." >&2
  exit 1
fi
set -a
# shellcheck source=site.env.example
source "$SLURM_DIR/site.env"
set +a
# shellcheck source=methods.sh
source "$SLURM_DIR/methods.sh"

OUTPUT_ROOT="${ADVEND_OUTPUT_ROOT:-$REPO_ROOT}"
cd "$REPO_ROOT"   # jobs start in the directory they were submitted from
mkdir -p logs

QUEUED=0
SKIPPED=0

# submit [sbatch options...] <batch script> [script args...]: sbatch with the
# site options from site.env; prints the job id.
submit () {
  local site=(--nodes 1 --time "$ADVEND_SLURM_TIME")
  [ -n "$ADVEND_SLURM_ACCOUNT" ] && site+=(--account "$ADVEND_SLURM_ACCOUNT")
  [ -n "$ADVEND_SLURM_QOS" ] && site+=(--qos "$ADVEND_SLURM_QOS")
  [ -n "$ADVEND_SLURM_PARTITION" ] && site+=(--partition "$ADVEND_SLURM_PARTITION")
  [ -n "$ADVEND_SLURM_GPUS" ] && site+=(--gpus-per-node "$ADVEND_SLURM_GPUS")
  if [ -n "${DRY_RUN:-}" ]; then
    echo "  sbatch ${site[*]} $*" >&2
    echo "dry-run"
    return
  fi
  sbatch --parsable "${site[@]}" "$@"
}

# queue <run name> <rounds> <checkpoint dir> [sbatch options...] -- <module> [args...]
# Queues `python -m <module> args... --resume` as <rounds> sequential jobs,
# unless <checkpoint dir> exists and RESUME is unset.
queue () {
  local name="$1" rounds="${ROUNDS:-$2}" guard="$3"
  shift 3
  local options=()
  while [ "$1" != "--" ]; do options+=("$1"); shift; done
  shift
  if [ -e "$guard" ] && [ -z "${RESUME:-}" ]; then
    echo "skip ${name}: ${guard} exists (RESUME=1 continues it)" >&2
    SKIPPED=$((SKIPPED + 1))
    return 0
  fi
  local job_id
  job_id=$(submit --array "1-${rounds}%1" --job-name "$name" --output "logs/${name}_p%a.out" \
                  "${options[@]}" "$SLURM_DIR/job.sh" "$@" --resume)
  echo "queued ${name}: ${rounds} rounds, job ${job_id}"
  QUEUED=$((QUEUED + 1))
  [ -n "${DRY_RUN:-}" ] || sleep 0.2
}

# check_engine <name>: fail early on a misspelled chess engine (names are case-sensitive
# and also name the output directories, so a typo would look like a real run).
check_engine () {
  local dir="${ADVEND_ENGINES_DIR:-$REPO_ROOT/engines}"
  [ -e "$dir/$1" ] || { echo "no engine binary $dir/$1 (available: $(ls "$dir" | tr '\n' ' '))" >&2; exit 1; }
}

# checkpoint_dir <setting> <run name>
checkpoint_dir () { echo "$OUTPUT_ROOT/checkpoints/$1/$2"; }

# suffix_of <replicate>: "base" is the unsuffixed first run, anything else (e.g. _r2) is appended.
suffix_of () { if [ "$1" = base ]; then echo ""; else echo "$1"; fi; }

# expand <template> <engine> <nodes> <pieces> [method]: fill {engine} {nodes} {pieces} {method}.
expand () {
  local t="$1"
  t="${t//\{engine\}/$2}"; t="${t//\{nodes\}/$3}"; t="${t//\{pieces\}/$4}"; t="${t//\{method\}/${5:-}}"
  echo "$t"
}

summary () {
  echo ""
  echo "Queued ${QUEUED} runs; skipped ${SKIPPED} that already exist."
  [ -z "${DRY_RUN:-}" ] || echo "(DRY_RUN: nothing was submitted)"
}
