"""Plumbing shared by every search method: CLI arguments, logging cadence, checkpoints.

Query accounting
----------------
All methods are compared on the same x-axis: the number of positions sent to
the oracle. A "step" is one unit of a method's budget (--budget). For the
single-chain methods (AS-LE, uniform, MH, SA) a step is one generated
position; for RRHC, tabu search and the EA it is one engine query, so a
neighborhood sweep advances the counter by the number of positions it scored.
Positions rejected before reaching the engine (illegal, terminal, ...) are
free for the query-counting methods.

Results are written every --log-frequency "log steps" of STEPS_PER_LOG_STEP
(1024) steps each. TensorBoard steps and the <k> in fens_<k>.csv count log
steps, so the experiments' --log-frequency 20 gives fens_20.csv, fens_40.csv,
... each covering 20 * 1024 = 20,480 steps.
"""

import argparse
import os
import pickle
from datetime import datetime

from adversarial_endgames.paths import output_dir

STEPS_PER_LOG_STEP = 1024


def default_run_name():
    return f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def log_interval(log_frequency):
    """Steps between two consecutive result writes."""
    return log_frequency * STEPS_PER_LOG_STEP


def add_run_args(parser, budget_default, budget_help, nodes_default=400):
    """Arguments every search method takes (pass nodes_default=None to omit --nodes)."""
    parser.add_argument("--budget", type=int, default=budget_default, help=budget_help)
    parser.add_argument("--burn-in", type=int, default=0,
                        help="Steps at the start whose adversarial positions are not recorded.")
    parser.add_argument("--log-frequency", type=int, default=20,
                        help=f"Write results every this many log steps of {STEPS_PER_LOG_STEP} steps.")
    parser.add_argument("--name", type=str, default=default_run_name(),
                        help="Run name; outputs go to <output dir>/<setting>/<name>.")
    parser.add_argument("--num-pieces", type=int, default=5,
                        help="Pieces per generated position (both sides, kings included).")
    if nodes_default is not None:
        parser.add_argument("--nodes", type=int, default=nodes_default,
                            help="Node budget of the engine under test.")
    parser.add_argument("--resume", default=False, action=argparse.BooleanOptionalAction,
                        help="Continue from this run's checkpoint if one exists.")
    return parser


def add_reward_args(parser):
    """Reward used by the baselines that need a scalar objective:

        reward = base_reward + reward_balance * [material roughly balanced]
                 + reward_fool * blunder_severity**2

    where blunder_severity is 0 (no mistake), 1 (outcome dropped one class)
    or 2 (win -> loss, or the engine returned no legal move). A position counts
    as adversarial when reward >= reward_fool.
    """
    parser.add_argument("--base-reward", type=float, default=0.1)
    parser.add_argument("--reward-balance", type=float, default=0.9,
                        help="Bonus for positions whose material balance is within the game's threshold.")
    parser.add_argument("--reward-fool", type=float, default=125,
                        help="Weight of the squared blunder severity; also the adversarial threshold.")
    return parser


# --- Checkpoints -------------------------------------------------------------
# Checkpoints are pickled dicts. Their keys are part of the on-disk format and
# must stay stable so that runs started before a change can still be resumed.

def checkpoint_path(setting, name, filename):
    """<output root>/checkpoints/<setting>/<name>/<filename>, with its directory created."""
    return os.path.join(output_dir("checkpoints", setting, name), filename)


def save_checkpoint(path, state):
    with open(path, "wb") as f:
        pickle.dump(state, f)


def load_checkpoint(path, resume):
    """The checkpoint at path, or None for a fresh start (no --resume, or no file yet)."""
    if not resume:
        return None
    if not os.path.exists(path):
        print(f"No checkpoint at {path}; starting fresh.")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# --- AS-LE global-discovery mode -----------------------------------------------
# When the AS-LE frontier is empty the next position is drawn by the global-
# discovery step. "uniform" draws a fresh sample from the same distribution as
# the uniform baseline. "walk" is the behavior every run before 2026-11-10 used:
# a random walk of at least 3 proposal steps from the last evaluated position,
# which stays close to the cluster that was just exhausted and so is NOT uniform.
DISCOVERY_MODES = ("uniform", "walk")


def add_discovery_arg(parser):
    parser.add_argument("--discovery", choices=DISCOVERY_MODES, default="uniform",
                        help="How to pick the next position when the frontier is empty: 'uniform' "
                             "(fresh uniform sample, default) or 'walk' (legacy >=3-step random walk "
                             "from the last evaluated position, used by all runs before 2026-11-10).")


def check_discovery_mode(checkpoint, args):
    """Refuse to resume a checkpoint written under a different --discovery mode.

    Checkpoints written before the flag existed carry no mode and were all
    produced by the legacy walk. Mixing modes would silently splice two
    different methods into one run directory.
    """
    saved = checkpoint.get("discovery", "walk")
    if saved != args.discovery:
        raise SystemExit(
            f"Checkpoint was written with --discovery {saved} but this run uses "
            f"--discovery {args.discovery}. Pass --discovery {saved} to resume it, "
            f"or use a new --name.")
