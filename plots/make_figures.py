#!/usr/bin/env python3
"""Regenerate the experiment figures of the paper.

Reads the experiment outputs (fens_<k>.csv files, see common.py) and writes
one PDF per figure.

Usage:
    python plots/make_figures.py                 # all figures
    python plots/make_figures.py uap-unified asle-ablation
    python plots/make_figures.py --data-dir /path/to/fens_v2 --out-dir figures

Figures (see plots/README.md for where each appears in the paper):
    uap-unified           uap_combined_6400.pdf, uap_combined_lower.pdf
    uap-summary           uap_plots_final_{asle,mcmc,gfn,ppo,uniform}.pdf
    uap-learning          uap_learning_comparison.pdf
    engine-effectiveness  engine_effectiveness.pdf
    asle-ablation         asle_ablation_{transform,restart}.pdf
    uap-variants          uap_variant_{draughts,xiangqi}.pdf
    transfer-matrix       transferability_matrix.pdf (from plots/data/transfer_matrix.npy)
"""

import argparse
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
# Embed TrueType (Type 42) fonts instead of Type 3, which PDF checkers reject.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import seaborn as sns

from common import (
    ABLATION_SETTING,
    COMPARISON_METHODS,
    DEFAULT_DATA_DIR,
    REPO_ROOT,
    ENGINE_COLORS,
    LEARNING_METHODS,
    ENGINES,
    EPISODES_PER_ITERATION,
    METHODS,
    NODE_BUDGETS,
    PIECE_COUNTS,
    RESTART_ABLATION,
    RESTART_ABLATION_RRHC,
    TRANSFORM_ABLATION,
    VARIANT_COMPARISON_METHODS,
    VARIANT_GAMES,
    VARIANT_NODE_BUDGET,
    default_problem_settings,
    find_method_run,
    find_run,
    gather_ablation_runs,
    gather_replicates,
    get_problem_setting,
    load_uap,
)

PLOTS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "figures")
DEFAULT_TRANSFER_MATRIX = os.path.join(PLOTS_DIR, "data", "transfer_matrix.npy")

# A log step is 1024 evaluations; figures show the first 2M evaluations.
TARGET_EPISODES = 2_000_000
TARGET_ITERATION = TARGET_EPISODES // EPISODES_PER_ITERATION
# Load slightly beyond the target so every run has a checkpoint at/near it.
MAX_LOAD_ITERATION = 2000


def _millions(x, pos):
    return f"{x / 1e6:.1f}M" if x != 0 else "0"


def _thousands(x, pos):
    if x >= 1e6:
        return f"{x * 1e-6:g}M"
    if x >= 1e3:
        return f"{x * 1e-3:g}K"
    return f"{x:g}"


def _log_label_ticks(lo, hi, min_ticks=4):
    """Label positions for a log axis spanning [lo, hi].

    Labelling every minor tick collides as soon as the data spans much less
    than a decade (2K,3K,...,9K in one panel height).  Walk a 1-2-5 style
    ladder from coarse to dense and take the first that yields enough labels,
    so a wide range gets decades only and a narrow one still gets a readable
    handful.
    """
    if not (lo > 0 and hi > lo):
        return None
    for ladder in ((1,), (1, 3), (1, 2, 5), (1, 1.5, 2, 3, 5, 7)):
        ticks = []
        exp = math.floor(math.log10(lo))
        while 10 ** exp <= hi:
            ticks += [s * 10 ** exp for s in ladder
                      if lo <= s * 10 ** exp <= hi]
            exp += 1
        if len(ticks) >= min_ticks:
            return ticks
    return ticks or None


def _save(fig, out_dir, filename):
    path = os.path.join(out_dir, filename)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# uap-summary: final UAP vs node budget, one figure per sampling method
# ---------------------------------------------------------------------------

def fig_uap_summary(uap_data, out_dir):
    rc = {
        "font.family": "serif",
        "font.size": 24,
        "axes.labelsize": 26,
        "axes.titlesize": 30,
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
        "legend.fontsize": 28,
    }
    data_keys = list(uap_data.keys())

    for method_label, method_suffix, _ in METHODS:
        methodname = {
            "AS-LE": "asle", "MH": "mcmc", "GFlowNet": "gfn",
            "PPO": "ppo", "Uniform": "uniform",
        }[method_label]

        # Final UAP for every engine/pieces/budget, averaged over the replicate
        # runs of the setting (mean of the aggregated curve's endpoint), with
        # the min-max envelope across runs kept for the error bars. Settings
        # with a single run reduce to that run with zero-length bars.
        means, err_lo, err_hi = {}, {}, {}
        global_min, global_max = float("inf"), float("-inf")
        for pieces in PIECE_COUNTS:
            for engine in ENGINES:
                ms, los, his = [], [], []
                for nodes in NODE_BUDGETS:
                    key = find_run(data_keys, engine, nodes, pieces, method_suffix)
                    runs = gather_replicates(uap_data, key) if key else []
                    if runs:
                        _, mean, lo, hi, _ = _aggregate_runs(runs)
                        m, l, h = mean[-1], lo[-1], hi[-1]
                        if m > 0:
                            global_min = min(global_min, l)
                            global_max = max(global_max, h)
                    else:
                        m = l = h = np.nan
                    ms.append(m); los.append(l); his.append(h)
                ms, los, his = np.array(ms), np.array(los), np.array(his)
                means[(pieces, engine)] = ms
                err_lo[(pieces, engine)] = np.nan_to_num(ms - los)
                err_hi[(pieces, engine)] = np.nan_to_num(his - ms)

        with plt.rc_context(rc):
            fig, axes = plt.subplots(
                nrows=1, ncols=2, figsize=(15, 6), sharey=True,
                gridspec_kw={"wspace": 0.05}, constrained_layout=True, dpi=300,
            )
            legend_handles = []
            for i, pieces in enumerate(PIECE_COUNTS):
                ax = axes[i]
                ax.set_title(f"{pieces} Pieces")
                for engine in ENGINES:
                    yerr = np.vstack([err_lo[(pieces, engine)],
                                      err_hi[(pieces, engine)]])
                    line = ax.errorbar(
                        NODE_BUDGETS, means[(pieces, engine)], yerr=yerr,
                        label=engine, color=ENGINE_COLORS[engine],
                        marker="o", linestyle="-", linewidth=3.0, markersize=10,
                        capsize=0, elinewidth=2.0,
                    )
                    if i == 0:
                        legend_handles.append(line)
                ax.set_yscale("log")
                ax.set_ylim(global_min * 0.9, global_max * 1.1)
                ax.grid(True, linestyle=":", linewidth=1.0, which="both", alpha=0.6)
                ax.set_xscale("log")
                ax.set_xticks(NODE_BUDGETS)
                ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
                # Label a chosen subset; keep the unlabelled minor ticks so the
                # grid stays dense.
                label_ticks = _log_label_ticks(*ax.get_ylim())
                if label_ticks:
                    ax.yaxis.set_major_locator(ticker.FixedLocator(label_ticks))
                ax.yaxis.set_minor_locator(
                    ticker.LogLocator(base=10, subs=tuple(np.arange(2, 10)),
                                      numticks=100))
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(_thousands))
                ax.yaxis.set_minor_formatter(ticker.NullFormatter())
                if i > 0:
                    ax.tick_params(labelleft=False, which="both")

            axes[0].set_ylabel("UAP", labelpad=10, fontweight="bold")
            fig.legend(handles=legend_handles, loc="outside upper center",
                       ncol=len(ENGINES), frameon=False)
            fig.supxlabel("Node Budget")
            _save(fig, out_dir, f"uap_plots_final_{methodname}.pdf")


# ---------------------------------------------------------------------------
# uap-main / uap-unified: UAP training curves per engine and piece count
# ---------------------------------------------------------------------------

def _block_width_ratios(num_blocks, num_engines, gap_ratio=0.2):
    """Column width ratios for piece-count blocks separated by a gap column."""
    ratios = []
    for b in range(num_blocks):
        ratios.extend([1] * num_engines)
        if b < num_blocks - 1:
            ratios.append(gap_ratio)
    return ratios


def _plot_method_curves(ax, uap_data, data_keys, engine, nodes, pieces,
                        methods=COMPARISON_METHODS, show_band=True):
    """Plot one curve per sampling method; returns the line handles.

    When a setting has several replicate runs (same directory name plus a
    ``_r<n>`` suffix) the curve is their mean with a shaded min-max band; a
    single-run setting plots as a plain line, so the figure degrades gracefully
    as replicates trickle in.

    ``show_band=False`` plots the means alone. The paper's engine-by-method
    grids use it: only Stockfish has replicates there, so a band would read as
    a property of that engine rather than of the sampler.
    """
    lines = []
    for method_label, spec, color in methods:
        key = find_method_run(data_keys, engine, nodes, pieces, spec)
        if key is None:
            print(f"Warning: no data for {engine} n{nodes} {pieces}p "
                  f"'{method_label}'.")
            continue
        runs = gather_replicates(uap_data, key)
        episodes, mean, lo, hi, n = _aggregate_runs(runs)
        line, = ax.plot(episodes, mean, label=method_label, color=color,
                        linewidth=2)
        if n > 1 and show_band:
            ax.fill_between(episodes, lo, hi, color=color, alpha=0.18,
                            linewidth=0)
        lines.append(line)
    return lines


def fig_uap_unified(uap_data, out_dir, node_budgets=(6400, 400),
                    methods=COMPARISON_METHODS,
                    filename="uap_combined_unified_axis.pdf",
                    show_band=True):
    data_keys = list(uap_data.keys())
    num_engines = len(ENGINES)
    num_rows = len(node_budgets)
    width_ratios = _block_width_ratios(len(PIECE_COUNTS), num_engines)

    # Global y-limits across all subplots.
    global_min, global_max = float("inf"), float("-inf")
    for nodes in node_budgets:
        for pieces in PIECE_COUNTS:
            for engine in ENGINES:
                for _, spec, _ in methods:
                    key = find_method_run(data_keys, engine, nodes, pieces, spec)
                    run = uap_data.get(key)
                    if run:
                        vals = list(run.values())
                        global_min = min(global_min, min(vals))
                        global_max = max(global_max, max(vals))
    global_min = max(global_min, 0.8)  # log scale needs a positive lower bound
    global_max = global_max * 1.5

    # Margins are set in inches and the canvas sized to fit, rather than as
    # fractions of a height that scales with the row count: a fixed fraction
    # left ~1.9in of dead space below the 4-row figure's x-label. The plot area
    # per row is unchanged, so both figures keep their previous proportions.
    plot_h = 2.08 if num_rows == 1 else 3.12 * num_rows
    top_in, bottom_in = (0.88, 1.05) if num_rows == 1 else (1.60, 0.95)
    legend_top_in = 0.32 if num_rows == 1 else 0.96
    fig_h = plot_h + top_in + bottom_in

    fig = plt.figure(figsize=(22, fig_h), dpi=300)
    gs = gridspec.GridSpec(nrows=num_rows, ncols=len(width_ratios), figure=fig,
                           width_ratios=width_ratios, wspace=0.13, hspace=0.13)
    legend_lines = []
    top_row_axes = {}
    for r, node_budget in enumerate(node_budgets):
        for b, pieces in enumerate(PIECE_COUNTS):
            for e, engine in enumerate(ENGINES):
                col = b * num_engines + b + e  # +b skips the gap columns
                share_ax = top_row_axes.get((b, e))
                ax = fig.add_subplot(gs[r, col], sharex=share_ax)
                if r == 0:
                    top_row_axes[(b, e)] = ax

                lines = _plot_method_curves(ax, uap_data, data_keys,
                                            engine, node_budget, pieces,
                                            methods=methods,
                                            show_band=show_band)
                if r == 0 and b == 0 and e == 0:
                    legend_lines = lines

                ax.grid(True, linestyle=":", linewidth=0.7, which="both")
                ax.tick_params(axis="both", which="major", labelsize=14)
                ax.set_yscale("log")
                ax.set_ylim(global_min, global_max)
                if r == num_rows - 1:
                    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_millions))
                else:
                    plt.setp(ax.get_xticklabels(), visible=False)
                if r == 0:
                    ax.set_title(f"{engine}", fontsize=24, pad=12)
                if e == 0:
                    ax.set_ylabel(f"UAP ({pieces} Pieces)", fontsize=24, labelpad=6)
                else:
                    ax.tick_params(labelleft=False)

            # Node budget label on the right edge of each row.
            if b == len(PIECE_COUNTS) - 1:
                ax.text(1.15, 0.5, f"{node_budget} Nodes", transform=ax.transAxes,
                        fontsize=24, rotation=-90, va="center", ha="center")

    supx_y = 0.10 / fig_h
    legend_y = 1 - legend_top_in / fig_h
    top = 1 - top_in / fig_h
    bottom = bottom_in / fig_h
    fig.supxlabel("Generated Positions", fontsize=24, y=supx_y)
    fig.legend(handles=legend_lines, loc="lower center",
               bbox_to_anchor=(0.5, legend_y), ncol=len(methods),
               fontsize=24, frameon=False)
    fig.subplots_adjust(top=top, bottom=bottom, right=0.93)
    _save(fig, out_dir, filename)


def fig_uap_unified_split(uap_data, out_dir):
    """Main-text figure (6400 nodes) plus appendix figure (lower budgets).

    The appendix figure stacks the four remaining node budgets into a single
    multi-row plot sharing one legend and y-axis. Both plot means only (see
    _plot_method_curves).
    """
    fig_uap_unified(uap_data, out_dir, node_budgets=(6400,),
                    filename="uap_combined_6400.pdf", show_band=False)
    fig_uap_unified(uap_data, out_dir, node_budgets=(3200, 1600, 800, 400),
                    filename="uap_combined_lower.pdf", show_band=False)


def fig_uap_learning(uap_data, out_dir):
    """Appendix figure: learning-based samplers vs AS-LE/MH/Uniform."""
    fig_uap_unified(uap_data, out_dir, methods=LEARNING_METHODS,
                    filename="uap_learning_comparison.pdf")


# ---------------------------------------------------------------------------
# engine-effectiveness: AS-LE UAP curves, piece counts x node budgets grid
# ---------------------------------------------------------------------------

# One representative color per engine, drawn from the engine's colormap.
GRID_COLORS = {
    "Stockfish": plt.cm.Blues(0.7),
    "Winter": plt.cm.Reds(0.7),
    "Floyd": plt.cm.Greens(0.7),
}


def fig_engine_effectiveness(uap_data, out_dir, method_suffix="novel_mutate"):
    data_keys = list(uap_data.keys())
    num_rows, num_cols = len(PIECE_COUNTS), len(NODE_BUDGETS)

    fig, axes = plt.subplots(num_rows, num_cols,
                             figsize=(4.5 * num_cols, 4 * num_rows),
                             dpi=300, sharex=True, sharey=True)
    for row, pieces in enumerate(PIECE_COUNTS):
        for col, nodes in enumerate(NODE_BUDGETS):
            ax = axes[row, col]
            for engine in ENGINES:
                key = find_run(data_keys, engine, nodes, pieces, method_suffix)
                run = uap_data.get(key)
                if not run:
                    print(f"Warning: no data for {engine} n{nodes} {pieces}p.")
                    continue
                iterations = np.array(sorted(it for it in run
                                             if it <= TARGET_ITERATION))
                values = np.array([run[it] for it in iterations])
                ax.plot(EPISODES_PER_ITERATION * iterations, values,
                        color=GRID_COLORS[engine], label=engine, linewidth=2.5)

            ax.grid(True, linestyle=":", linewidth=0.7, which="both")
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(f"{nodes} Nodes", fontsize=18, pad=10)
            if col == 0:
                ax.set_ylabel(f"{pieces} Pieces\nUAP", fontsize=18, labelpad=10)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(_millions))
            ax.tick_params(axis="both", which="major", labelsize=16)

    fig.supxlabel("Generated Positions", fontsize=20, y=0.02)
    handles = [plt.Line2D([0], [0], color=GRID_COLORS[e], lw=3) for e in ENGINES]
    fig.legend(handles, ENGINES, loc="lower center", bbox_to_anchor=(0.5, 0.93),
               ncol=len(ENGINES), fontsize=18)
    fig.tight_layout(rect=[0.03, 0.03, 1, 0.93])
    _save(fig, out_dir, "engine_effectiveness.pdf")


# ---------------------------------------------------------------------------
# asle-ablation: AS-LE hyperparameter ablations (Stockfish, 6400 nodes, 5 pieces)
# ---------------------------------------------------------------------------

def _drop_incomplete(runs):
    """Keep replicates that cover the plotted range; if none did, keep all.

    A replicate counts as complete once it reaches TARGET_ITERATION (2M
    evaluations, the extent of every figure).

    An unfinished replicate stops short of the target. Because
    ``_aggregate_runs`` intersects the replicates' grids, one such run would
    truncate the whole curve (and its endpoint), so short replicates are dropped
    whenever a completed sibling exists. A setting whose only run is unfinished
    keeps that run and plots what it has.
    """
    complete = [r for r in runs if r and max(r) >= TARGET_ITERATION]
    if complete and len(complete) < len(runs):
        print(f"  (dropping {len(runs) - len(complete)} in-progress replicate(s) "
              f"of {len(runs)}; keeping {len(complete)} complete)")
    return complete or runs


def _aggregate_runs(runs):
    """(episodes, mean, lo, hi) over replicate runs on their common iterations.

    Curves are cumulative UAP keyed by iteration; the shared iteration grid is
    the intersection across replicates (all log every 20 up to 2000, so this is
    the full grid unless a run stopped short). lo/hi are the min/max envelope.
    In-progress replicates are dropped first (see ``_drop_incomplete``).
    """
    runs = _drop_incomplete(runs)
    iters = sorted(set.intersection(*[{it for it in r if it <= MAX_LOAD_ITERATION}
                                      for r in runs]))
    iters = np.array(iters)
    mat = np.array([[r[it] for it in iters] for r in runs])
    return (EPISODES_PER_ITERATION * iters, mat.mean(axis=0),
            mat.min(axis=0), mat.max(axis=0), len(runs))


def _ablation_curves(uap_data, methods, rrhc=None):
    """[(label, color, episodes, mean, lo, hi)] per setting, replicates aggregated.

    `methods` entries are (label, color, matcher); `rrhc` is an optional
    (label, color, spec) single-run reference resolved via find_method_run.
    """
    engine, nodes, pieces = ABLATION_SETTING
    curves = []
    for label, color, matcher in methods:
        runs = gather_ablation_runs(uap_data, matcher,
                                    get_problem_setting(engine, nodes, pieces))
        if not runs:
            print(f"Warning: no ablation data for '{label}'.")
            continue
        episodes, mean, lo, hi, n = _aggregate_runs(runs)
        curves.append((label, color, episodes, mean, lo, hi, n))
    if rrhc is not None:
        label, color, spec = rrhc
        key = find_method_run(list(uap_data), engine, nodes, pieces, spec)
        if key is not None:
            # Aggregate RRHC's replicates into a band like the AS-LE settings.
            runs = gather_replicates(uap_data, key)
            episodes, mean, lo, hi, n = _aggregate_runs(runs)
            curves.append((label, color, episodes, mean, lo, hi, n))
    return curves


def _plot_ablation_panel(ax, curves, ylim, xlim, legend_title=None):
    """One ablation panel: mean UAP curve per setting with a min-max band.

    Labels carry no numbers (matching the other figures); the curves are told
    apart by color, and ablation_stats.py prints their endpoints.
    """
    handles = []
    for label, color, episodes, mean, lo, hi, n in curves:
        line, = ax.plot(episodes, mean, color=color, linewidth=2, label=label)
        if n > 1:
            ax.fill_between(episodes, lo, hi, color=color, alpha=0.18,
                            linewidth=0)
        handles.append(line)

    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.set_xlim(*xlim)
    # Font sizes allow for the ~0.45x reduction of two panels side by side in
    # a two-column figure, so they land near the paper's body size in print.
    ax.grid(True, linestyle=":", linewidth=0.7, which="both")
    ax.tick_params(axis="both", which="major", labelsize=18)
    ax.set_xticks(np.arange(0, xlim[1] + 1, 500_000))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_millions))
    ax.set_xlabel("Generated Positions", fontsize=20)
    ax.set_ylabel("UAP", fontsize=20)
    legend = ax.legend(handles=handles, fontsize=17, loc="lower right",
                       frameon=False, title=legend_title,
                       title_fontsize=17)
    if legend_title:
        legend.get_title().set_multialignment("center")
    return handles


def fig_asle_ablation(uap_data, out_dir):
    """Two appendix figures: transform-frequency and restart-frequency sweeps."""
    panels = {
        "transform": _ablation_curves(uap_data, TRANSFORM_ABLATION),
        "restart": _ablation_curves(uap_data, RESTART_ABLATION,
                                    rrhc=RESTART_ABLATION_RRHC),
    }

    # Shared axis limits so the two panels can be read against each other; the
    # band envelope (lo/hi) sets the range, not just the means.
    values = [v for curves in panels.values()
              for _, _, _, mean, lo, hi, _ in curves for v in (*lo, *hi, *mean)]
    episodes = [e for curves in panels.values()
                for _, _, eps, *_ in curves for e in eps]
    # A little headroom below the lowest curve leaves room for the legends.
    ylim = (max(min(values), 0.8) * 0.45, max(values) * 1.6)
    xlim = (0, max(episodes))

    legend_titles = {"transform": "$p_t$", "restart": None}
    for name, curves in panels.items():
        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)
        _plot_ablation_panel(ax, curves, ylim, xlim,
                             legend_title=legend_titles[name])
        fig.tight_layout()
        _save(fig, out_dir, f"asle_ablation_{name}.pdf")


# ---------------------------------------------------------------------------
# uap-variants: method comparison for the non-chess games (draughts, xiangqi)
# ---------------------------------------------------------------------------

def fig_uap_variants(uap_data, out_dir):
    """The chess method comparison repeated for each other game.

    One figure per game at the 6400-node budget, a panel per piece count, the
    same methods and colors as the chess comparison. Each game has a single
    engine, so the panels vary the piece count rather than the engine.
    """
    data_keys = list(uap_data.keys())
    for key, _title, engine, piece_counts in VARIANT_GAMES:
        # Global y-limits across the game's panels.
        gmin, gmax = float("inf"), float("-inf")
        for pieces in piece_counts:
            for _, spec, _ in VARIANT_COMPARISON_METHODS:
                run = uap_data.get(find_method_run(
                    data_keys, engine, VARIANT_NODE_BUDGET, pieces, spec))
                if run:
                    vals = list(run.values())
                    gmin, gmax = min(gmin, min(vals)), max(gmax, max(vals))
        gmin, gmax = max(gmin, 0.8), gmax * 1.5

        ncols = len(piece_counts)
        fig, axes = plt.subplots(1, ncols, figsize=(6.0 * ncols, 4.6), dpi=300,
                                 sharey=True, squeeze=False)
        axes = axes[0]
        legend_lines = []
        for i, pieces in enumerate(piece_counts):
            ax = axes[i]
            lines = _plot_method_curves(ax, uap_data, data_keys, engine,
                                        VARIANT_NODE_BUDGET, pieces,
                                        methods=VARIANT_COMPARISON_METHODS)
            if i == 0:
                legend_lines = lines
            ax.set_yscale("log")
            ax.set_ylim(gmin, gmax)
            ax.grid(True, linestyle=":", linewidth=0.7, which="both")
            ax.tick_params(axis="both", which="major", labelsize=16)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(_millions))
            ax.set_title(f"{pieces} Pieces", fontsize=20, pad=10)
            if i == 0:
                ax.set_ylabel("UAP", fontsize=20, labelpad=8)
            else:
                ax.tick_params(labelleft=False)

        fig.supxlabel("Generated Positions", fontsize=20, y=-0.02)
        fig.legend(handles=legend_lines, loc="lower center",
                   bbox_to_anchor=(0.5, 0.98),
                   ncol=len(VARIANT_COMPARISON_METHODS), fontsize=17,
                   frameon=False)
        _save(fig, out_dir, f"uap_variant_{key}.pdf")


# ---------------------------------------------------------------------------
# transfer-matrix: adversarial position transferability heatmap
# ---------------------------------------------------------------------------

def fig_transfer_matrix(matrix_path, out_dir,
                        engines=ENGINES, node_budgets=(6400, 3200, 1600, 800, 400)):
    matrix = np.load(matrix_path)
    n = matrix.shape[0]
    assert n == len(engines) * len(node_budgets), \
        f"matrix is {matrix.shape}, expected {len(engines) * len(node_budgets)}"

    labels = [str(nodes) for _ in engines for nodes in node_budgets]
    group_ranges = [(i * len(node_budgets), (i + 1) * len(node_budgets))
                    for i in range(len(engines))]

    size_pixels, dpi = 1800, 300
    fig, ax = plt.subplots(1, 1, figsize=(9 * size_pixels / dpi / 3,
                                          3.0 * size_pixels / dpi), dpi=dpi)
    sns.heatmap(100 * matrix, ax=ax, linewidth=2.5, mask=np.eye(n),
                annot=False, cmap="coolwarm",
                cbar_kws={"shrink": 0.6, "location": "bottom", "pad": 0.11},
                vmin=0, vmax=100)

    # Cell labels are drawn here rather than with annot=True: seaborn 0.12 on
    # matplotlib >= 3.8 annotates only the first row of a heatmap. Text color
    # follows seaborn's own rule (dark text on light cells).
    cmap = plt.get_cmap("coolwarm")
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            value = 100 * matrix[i, j]
            light = sns.utils.relative_luminance(cmap(value / 100)) > .408
            ax.text(j + 0.5, i + 0.5, f"{value:.0f}", ha="center",
                    va="center", fontsize=26,
                    color="black" if light else "white")

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=26)
    cbar.set_label("APT (%)", fontsize=26)
    cbar.outline.set_visible(True)
    cbar.outline.set_edgecolor("black")
    cbar.ax.set_frame_on(True)

    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=26)
    ax.set_yticklabels(labels, rotation=0, fontsize=26)
    ax.set_xlabel("Target Setting", fontsize=25, labelpad=45)
    ax.set_ylabel("Source Setting", fontsize=25, labelpad=75)

    # Engine group labels and separators on both axes.
    for label, (start, end) in zip(engines, group_ranges):
        mid = (start + end) / 2
        ax.text(mid, n + 1.4, label, ha="center", va="center", fontsize=26,
                transform=ax.transData)
        ax.text(-1.6, mid, label, ha="center", va="center", fontsize=26,
                transform=ax.transData, rotation=90)
    for _, (start, end) in enumerate(group_ranges[:-1]):
        ax.vlines(x=end, ymin=0, ymax=n, color="black", linewidth=2.5)
        ax.hlines(y=end, xmin=0, xmax=n, color="black", linewidth=2.5)

    # Outer border.
    for pos in (0, n):
        ax.hlines(y=pos, xmin=0, xmax=n, color="black", linewidth=5)
        ax.vlines(x=pos, ymin=0, ymax=n, color="black", linewidth=5)

    fig.tight_layout()
    _save(fig, out_dir, "transferability_matrix.pdf")


# ---------------------------------------------------------------------------

FIGURES = {
    "uap-summary": fig_uap_summary,
    "uap-unified": fig_uap_unified_split,
    "uap-learning": fig_uap_learning,
    "engine-effectiveness": fig_engine_effectiveness,
    "asle-ablation": fig_asle_ablation,
    "uap-variants": fig_uap_variants,
    "transfer-matrix": fig_transfer_matrix,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", choices=[[], *FIGURES],
                        default=[], help="figures to generate (default: all)")
    parser.add_argument("--data-dir", action="append", default=None,
                        help="experiment output tree (fens_v2); repeat to merge several, "
                             "later ones winning for runs present in more than one "
                             f"(default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help="where to write the PDFs (default: figures/)")
    parser.add_argument("--transfer-matrix", default=DEFAULT_TRANSFER_MATRIX,
                        help="transferability matrix .npy")
    args = parser.parse_args()

    figures = args.figures or list(FIGURES)
    data_dirs = args.data_dir or [DEFAULT_DATA_DIR]
    os.makedirs(args.out_dir, exist_ok=True)

    problems = set()
    if any(f in ("uap-unified", "uap-summary", "uap-learning",
                 "engine-effectiveness") for f in figures):
        problems |= default_problem_settings()
    if "asle-ablation" in figures:
        problems.add(get_problem_setting(*ABLATION_SETTING))
    if "uap-variants" in figures:
        problems |= {get_problem_setting(engine, VARIANT_NODE_BUDGET, pieces)
                     for _, _, engine, piece_counts in VARIANT_GAMES
                     for pieces in piece_counts}
    uap_data = {}
    if problems:
        print(f"Loading experiment data from {', '.join(data_dirs)} ...")
        uap_data = load_uap(data_dirs, max_iteration=MAX_LOAD_ITERATION,
                            problems=problems)
        print(f"Loaded {len(uap_data)} runs.")

    for name in figures:
        print(f"--- {name} ---")
        if name == "transfer-matrix":
            fig_transfer_matrix(args.transfer_matrix, args.out_dir)
        else:
            FIGURES[name](uap_data, args.out_dir)


if __name__ == "__main__":
    main()
