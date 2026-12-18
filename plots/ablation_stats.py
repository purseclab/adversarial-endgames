#!/usr/bin/env python3
"""Print the AS-LE ablation table of the paper's appendix.

Reports the mean and sample standard deviation of the final UAP over each
setting's replicates. The default setting (p_t = 0.1, restart on exhaustion)
counts the main-results AS-LE run as one of its replicates; RRHC is shown for
reference. Runs are matched by the same predicates the figures use
(common.TRANSFORM_ABLATION etc.).

Usage:
    python plots/ablation_stats.py [--data-dir DIR ...]
"""

import argparse
import statistics as st

from common import (
    ABLATION_SETTING,
    DEFAULT_DATA_DIR,
    RESTART_ABLATION,
    RESTART_ABLATION_RRHC,
    TRANSFORM_ABLATION,
    find_method_run,
    gather_ablation_runs,
    gather_replicates,
    get_problem_setting,
    load_uap,
)

MAX_ITERATION = 2000


def _endpoints(runs):
    """Final cumulative UAP of each replicate run that reached MAX_ITERATION.

    Mirrors the figures' completeness rule: unfinished replicates are dropped
    when a completed sibling exists, so a partial run doesn't skew mean/std.
    """
    complete = [run for run in runs if run and max(run) >= MAX_ITERATION]
    kept = complete or [run for run in runs if run]
    return [run[max(run)] for run in kept]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", action="append", default=None,
                        help="experiment output tree (fens_v2); repeat to merge "
                             f"several (default: {DEFAULT_DATA_DIR})")
    args = parser.parse_args()

    engine, nodes, pieces = ABLATION_SETTING
    setting = {get_problem_setting(engine, nodes, pieces)}
    data = load_uap(args.data_dir or [DEFAULT_DATA_DIR],
                    max_iteration=MAX_ITERATION, problems=setting)

    rows = []  # (label, endpoint values)
    for label, _color, matcher in TRANSFORM_ABLATION:
        rows.append((label, _endpoints(gather_ablation_runs(data, matcher))))
    for label, _color, matcher in RESTART_ABLATION:
        if "exhaustion" in label:
            continue  # same runs as the transform default
        rows.append((label, _endpoints(gather_ablation_runs(data, matcher))))
    rlabel, _rcolor, rspec = RESTART_ABLATION_RRHC
    rkey = find_method_run(list(data), engine, nodes, pieces, rspec)
    rrhc_runs = gather_replicates(data, rkey) if rkey else []
    rows.append((rlabel + " (reference)", _endpoints(rrhc_runs)))

    print(f"{engine}, {nodes} nodes, {pieces} pieces\n")
    print(f"{'variant':32s} {'n':>2s} {'mean':>9s} {'std':>8s}   values")
    for label, vals in rows:
        if not vals:
            print(f"{label:32s} {'--':>2s} {'--':>9s} {'--':>8s}")
            continue
        mean = st.mean(vals)
        std = st.stdev(vals) if len(vals) > 1 else 0
        shown = ", ".join(f"{v:,}" for v in sorted(vals))
        print(f"{label:32s} {len(vals):2d} {mean:9,.0f} {std:8,.0f}   {shown}")


if __name__ == "__main__":
    main()
