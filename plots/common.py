"""Shared data loading and plot settings for the paper's figures.

Experiment results live in a directory tree of the form

    <data_dir>/<setting>/<run name>/fens_<k>.csv

as written by the experiments in ``src/adversarial_endgames`` (see the
top-level README, "Outputs"). <setting> encodes game, engine, node budget and
piece count (e.g. ``Stockfish_us__move_n400_5``); <run name> identifies the
method and replicate (e.g. ``Stockfish_n400_5_novel_mutate``). Each
``fens_<k>.csv`` holds the adversarial positions found since the previous
file, where k counts log steps of 1024 evaluations.
"""

import os
import re
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Default data directory: the experiments' own output tree.
DEFAULT_DATA_DIR = os.path.join(
    os.path.expanduser(os.environ.get("ADVEND_OUTPUT_ROOT", REPO_ROOT)), "fens_v2"
)

# Evaluations per log step (one fens_<k>.csv index step).
EPISODES_PER_ITERATION = 1024

ENGINES = ["Stockfish", "Winter", "Floyd"]
NODE_BUDGETS = [400, 800, 1600, 3200, 6400]
PIECE_COUNTS = [5, 6]

# --- Run names ---------------------------------------------------------------
# A method is located in a setting by a "spec":
#   {"suffix": s}       run name contains s, e.g. Stockfish_n400_5_novel_mutate
#                       (AS-LE, MH, uniform sampling, the legacy GFlowNet/PPO)
#   {"prefixes": [..]}  run name is <prefix><engine>_n<nodes>_<pieces>, e.g.
#                       SA_Stockfish_n400_5; earlier prefixes take priority.
# Replicates share the run name plus a "_r<n>" suffix (see gather_replicates).
#
# RRHC: the paper's Stockfish 400/1600/6400-node RRHC runs are RRHC_stoch_v2_*
# (rerun after a fix to the acceptance rule); every other setting ran the fixed
# code as RRHC_stoch_*. Preferring the v2 name always selects the fixed runs.

# (label, run-name substring, color) per sampling method, for the per-method
# summary figures (uap_plots_final_*).
METHODS = [
    ("AS-LE", "novel_mutate", "#1f77b4"),
    ("MH", "mcmc_transform", "#1a9363"),
    ("GFlowNet", "mr", "#d62728"),
    ("PPO", "ppo", "#9467bd"),
    ("Uniform", "persimple", "grey"),
]

# Methods in the method-comparison figures, in legend order: (label, spec, color).
# The colors were checked for color-vision-deficiency safety: adjacent legend
# entries stay clearly apart, and every line has at least 3:1 contrast on white.
COMPARISON_METHODS = [
    ("AS-LE", {"suffix": "novel_mutate"}, "#1f77b4"),
    ("RRHC", {"prefixes": ["RRHC_stoch_v2_", "RRHC_stoch_"]}, "#a50f15"),
    ("SA", {"prefixes": ["SA_"]}, "#d95712"),
    ("EA", {"prefixes": ["EA_"]}, "#54278f"),
    ("TS", {"prefixes": ["TS_"]}, "#cc79a7"),
    ("MH", {"suffix": "mcmc_transform"}, "#1a9363"),
    ("Uniform", {"suffix": "persimple"}, "#595959"),
]

# The learned samplers (legacy/) against AS-LE, MH and uniform sampling.
# GFlowNet and PPO get hues no combinatorial baseline uses, so a color never
# names two different methods across figures.
LEARNING_METHODS = [
    ("AS-LE", {"suffix": "novel_mutate"}, "#1f77b4"),
    ("GFlowNet", {"suffix": "mr"}, "#a63603"),
    ("PPO", {"suffix": "ppo"}, "#7a0177"),
    ("MH", {"suffix": "mcmc_transform"}, "#1a9363"),
    ("Uniform", {"suffix": "persimple"}, "#595959"),
]

ENGINE_COLORS = {
    "Stockfish": "#1f77b4",
    "Winter": "#2ca02c",
    "Floyd": "#d62728",
}

# --- Other games: international draughts and xiangqi ------------------------
# scripts/slurm/game_runs.sh names every method by a prefix: NS_ = AS-LE,
# MCMC_ = MH, US_ = uniform sampling, plus SA_/EA_/TS_/RRHC_stoch_. The engine
# name carries the game (draughts_Scan, xiangqi_Pikafish), so find_method_run
# resolves these specs unchanged. Colors and order match COMPARISON_METHODS.
VARIANT_COMPARISON_METHODS = [
    ("AS-LE", {"prefixes": ["NS_"]}, "#1f77b4"),
    ("RRHC", {"prefixes": ["RRHC_stoch_"]}, "#a50f15"),
    ("SA", {"prefixes": ["SA_"]}, "#d95712"),
    ("EA", {"prefixes": ["EA_"]}, "#54278f"),
    ("TS", {"prefixes": ["TS_"]}, "#cc79a7"),
    ("MH", {"prefixes": ["MCMC_"]}, "#1a9363"),
    ("Uniform", {"prefixes": ["US_"]}, "#595959"),
]

# (key, display title, engine, piece counts) per game, all at 6400 nodes.
# Xiangqi omits 4 pieces: every method finds fewer than ten positions there.
VARIANT_GAMES = [
    ("draughts", "International Draughts", "draughts_Scan", [5, 6, 7]),
    ("xiangqi", "Xiangqi", "xiangqi_Pikafish", [5, 6]),
]
VARIANT_NODE_BUDGET = 6400

# --- AS-LE ablations (scripts/slurm/chess_ablation.sh) -----------------------
# Runs are named ABL_<tag>_<engine>_n<nodes>_<pieces>_r<replicate>: tp<value>
# for the transform-probability sweep, ra<value> for the stagnation restart.
# All of them use the setting below.
ABLATION_PREFIX = "ABL_"
ABLATION_SETTING = ("Stockfish", 6400, 5)


def ablation_matcher(*prefixes, include_novel_mutate=False):
    """Predicate selecting the replicate runs of one ablation setting.

    Prefixes end in "_" so that tp0.1 does not also match tp0.25. With
    ``include_novel_mutate``, the default setting (p_t = 0.1, restart on
    exhaustion) also counts the main-results AS-LE run as a replicate. Only the
    base run (name ending in ``novel_mutate``) is matched: its ``_r2``/``_r3``
    replicates are the ABL_tp0.1_ runs under another name, and matching them
    too would count those runs twice.
    """
    def matches(solution):
        if include_novel_mutate and solution.endswith("novel_mutate"):
            return True
        return solution.startswith(prefixes)
    return matches


# (label, color, matcher) per setting. The colors are distinct hues that also
# differ in lightness, so they stay apart in grayscale; p_t = 0.1 keeps AS-LE's blue.
TRANSFORM_ABLATION = [
    ("0.05", "#009E73", ablation_matcher("ABL_tp0.05_")),
    ("0.1 (default)", "#1f77b4",
     ablation_matcher("ABL_tp0.1_", include_novel_mutate=True)),
    ("0.25", "#D55E00", ablation_matcher("ABL_tp0.25_")),
    ("0.5", "#54278f", ablation_matcher("ABL_tp0.5_")),
]

RESTART_ABLATION = [
    ("AS-LE (restart on exhaustion)", "#1f77b4",
     ablation_matcher("ABL_tp0.1_", include_novel_mutate=True)),
    ("AS-LE + restart after 1024", "#54278f", ablation_matcher("ABL_ra1024_")),
]

# RRHC reference curve for the restart panel.
RESTART_ABLATION_RRHC = ("RRHC", "#a50f15",
                         {"prefixes": ["RRHC_stoch_v2_", "RRHC_stoch_"]})


def gather_ablation_runs(uap_data, matcher, problem=None):
    """All loaded run curves (one per replicate) whose run name matches.

    Pass ``problem`` whenever ``uap_data`` holds more than the ablation
    setting: the default matcher also accepts the main-results AS-LE run,
    which exists in every setting.
    """
    return [run for (prob, solution), run in uap_data.items()
            if matcher(solution) and (problem is None or prob == problem)]


def get_problem_setting(engine, nodes, pieces, ucinewgame=True):
    """Directory name of a setting (see adversarial_endgames.paths.setting_name)."""
    ng_str = "_us_" if ucinewgame else ""
    return f"{engine}{ng_str}_move_n{nodes}_{pieces}"


def default_problem_settings():
    """The chess settings covered by the paper's figures."""
    return {
        get_problem_setting(engine, nodes, pieces)
        for engine in ENGINES
        for nodes in NODE_BUDGETS
        for pieces in PIECE_COUNTS
    }


def find_runs(data_dir=DEFAULT_DATA_DIR, problems=None, solution_filter=None):
    """Return {(setting, run name): directory} for all runs.

    ``problems`` optionally restricts to a set of setting names;
    ``solution_filter`` is an optional predicate on the run name.
    """
    runs = {}
    for problem in sorted(os.listdir(data_dir)):
        problem_dir = os.path.join(data_dir, problem)
        if not os.path.isdir(problem_dir):
            continue
        if problems is not None and problem not in problems:
            continue
        for solution in sorted(os.listdir(problem_dir)):
            solution_dir = os.path.join(problem_dir, solution)
            if not os.path.isdir(solution_dir):
                continue
            if solution_filter is not None and not solution_filter(solution):
                continue
            runs[(problem, solution)] = solution_dir
    return runs


def get_iteration_files(run_dir):
    """Sorted [(k, path)] of the fens_<k>.csv files of a run."""
    iteration_files = []
    for file in os.listdir(run_dir):
        if file.startswith("fens_") and file.endswith(".csv"):
            try:
                iteration = int(file.split("_")[1].split(".")[0])
            except (ValueError, IndexError):
                print(f"Warning: could not parse filename '{file}' in {run_dir}.")
                continue
            iteration_files.append((iteration, os.path.join(run_dir, file)))
    iteration_files.sort()
    return iteration_files


def _read_fens(file_path):
    """Yield the position of every "<position>, <move>," row of a file.

    The position is split off from the right: draughts positions contain bare
    commas (e.g. ``B:W15,47:B20,3,7``), while neither positions nor moves
    contain ", ", so everything before the last ", " is the position in every
    game (rows without a move field are yielded whole).
    """
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip().rstrip(",").rstrip()
            if not line:
                continue
            if ", " in line:
                line = line.rsplit(", ", 1)[0]
            yield line


def count_unique_fens(data_dir=DEFAULT_DATA_DIR, max_iteration=None,
                      problems=None, solution_filter=None):
    """Cumulative unique adversarial positions (UAP) per run.

    Returns {(setting, run name): {k: cumulative unique position count}}.
    """
    results = defaultdict(dict)
    for key, run_dir in find_runs(data_dir, problems=problems,
                                  solution_filter=solution_filter).items():
        unique_fens = set()
        for iteration, file_path in get_iteration_files(run_dir):
            if max_iteration is not None and iteration > max_iteration:
                break
            unique_fens.update(_read_fens(file_path))
            results[key][iteration] = len(unique_fens)
    return dict(results)


def load_uap(data_dirs, max_iteration=None, problems=None, solution_filter=None):
    """count_unique_fens over several data directories, merged.

    A run present in more than one directory is taken from the last one.
    """
    merged = {}
    for data_dir in data_dirs:
        merged.update(count_unique_fens(data_dir, max_iteration=max_iteration,
                                        problems=problems,
                                        solution_filter=solution_filter))
    return merged


def find_run(data_keys, engine, nodes, pieces, method_suffix):
    """First (setting, run name) key matching the setting and method substring."""
    problem_str = get_problem_setting(engine, nodes, pieces)
    for problem, solution in sorted(data_keys):
        if problem == problem_str and method_suffix in solution:
            return (problem, solution)
    return None


def find_method_run(data_keys, engine, nodes, pieces, spec):
    """Resolve a method spec to a (setting, run name) key.

    For a suffix spec the base run is preferred over its replicates, since
    ``..._novel_mutate`` sorts before ``..._novel_mutate_r2``.
    """
    if "suffix" in spec:
        return find_run(data_keys, engine, nodes, pieces, spec["suffix"])
    problem = get_problem_setting(engine, nodes, pieces)
    for prefix in spec["prefixes"]:
        key = (problem, f"{prefix}{engine}_n{nodes}_{pieces}")
        if key in data_keys:
            return key
    return None


def gather_replicates(uap_data, base_key):
    """All replicate run curves for a resolved method key.

    A replicate has the base run name plus a ``_r<n>`` suffix (the base run
    counts as one replicate). Any trailing ``_r<digits>`` is stripped from the
    key first, so this works whether the key names the base or a replicate.
    """
    problem, solution = base_key
    base = re.sub(r"_r\d+$", "", solution)
    return [run for (p, s), run in uap_data.items()
            if p == problem and (s == base or s.startswith(base + "_r"))]
