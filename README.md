# Discovery of Adversarial Endgame Chess Positions

Code for the KDD 2027 paper

> Jonathan Rosenthal, Ananth Shreekumar, Ruoyu Song, Raymond Muller, Zengxiang Lei,
> and Z. Berkay Celik. *Discovery of Adversarial Endgame Chess Positions.*
> In Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and
> Data Mining (KDD '27). [doi:10.1145/3862868.3871193](https://doi.org/10.1145/3862868.3871193)

- Data (adversarial positions found in the paper's runs): [doi:10.5281/zenodo.25391542](https://doi.org/10.5281/zenodo.25391542)

This code searches the space of endgame positions for **adversarial
positions**: positions where a strong engine, at a fixed node budget, plays a
move that worsens its game-theoretic outcome (a win thrown into a draw or a
loss, or a draw into a loss). An endgame tablebase is the ground-truth oracle,
so every reported mistake is exact.

Three games are supported, each with its own engine under test and oracle:

| Game | Engine under test | Oracle |
|---|---|---|
| chess | any UCI engine (Stockfish, ...) via python-chess | Syzygy WDL tables |
| international draughts | Scan 3.1 (Hub protocol, bitbases disabled) | Kingsrow WLD database v2, via `tools/egdb_probe` |
| xiangqi | Pikafish (UCI) | chessdb.cn DTC tables, via `tools/xqtb_probe` |

The paper's starting observation is that adversarial positions cluster: a
neighbor of a known adversarial position is far more likely to be adversarial
than a neighbor of an ordinary position. The neighbor-density analysis
(`*.density`) measures this directly, with a neighbor being any position one
piece relocation away.

The proposed method is **AS-LE** (Adversarial Search via Local Exploration),
which exploits the clustering: it evaluates random positions until one fools
the engine, then explores that cluster depth first. Each adversarial position
pushes all of its neighbors onto a stack, where a neighbor moves one piece to
an empty square and, for a non-king piece, resamples its type with probability
0.1 (`--transform-prob`). AS-LE is compared against Metropolis-Hastings,
simulated annealing, random-restart hill climbing, tabu search, an
evolutionary algorithm and uniform sampling, all on the same reward and the
same query budget, and against the GFlowNet and PPO generators in `legacy/`.

The engines and versions used in the paper:

| Game | Engines |
|---|---|
| chess | Stockfish dev-20241004-81c1d310, Winter v4.02, Floyd v0.9; Monty dev-20260713-0950aff1 (density analysis only) |
| international draughts | Scan 3.1 |
| xiangqi | Pikafish dev-20260716-7c09ec25 |

The code was refactored for readability for this release, with the help of
Claude Opus 5.5. The experiments in the paper were run with the original
version; run names and file formats are unchanged.

## Installation

```bash
conda create -n adversarial-endgames python=3.12 && conda activate adversarial-endgames
pip install -r requirements.txt          # or: pip install -e .
```

Then install the assets for the games you need:

- **Chess.** Put engine binaries in `engines/<name>` (e.g. `engines/Stockfish`)
  and download the [Syzygy tables](https://syzygy-tables.info/) for up to 6 pieces.
  Point `ADVEND_SYZYGY_PATH` (or `--syzygy-path`) at them.
- **Draughts.** `scripts/setup/setup_draughts.sh [dir]` downloads and builds
  Scan 3.1 and the Kingsrow database, and builds `tools/egdb_probe`.
  Needs g++, cmake and 7z.
- **Xiangqi.** `scripts/setup/setup_xiangqi.sh [dir]` downloads the DTC tables
  (~21 GB for up to 6 pieces), builds Pikafish, and builds `tools/xqtb_probe`.

## Running

Run from the repository root with `src/` on the Python path (or after `pip install -e .`):

```bash
export PYTHONPATH=src ADVEND_SYZYGY_PATH=/path/to/syzygy

# AS-LE on chess: Stockfish at 400 nodes, 5-piece positions, 2,048,000 evaluations
python -m adversarial_endgames.chess.asle --engine Stockfish --nodes 400 --num-pieces 5 \
    --budget 2048000 --name my_run

# a baseline on the same setting, and the same method on draughts
python -m adversarial_endgames.chess.baselines.sa --engine Stockfish --nodes 400 --num-pieces 5 --budget 2048000 --name my_sa
python -m adversarial_endgames.draughts.asle --nodes 400 --num-pieces 5 --budget 2048000 --name my_run
```

Every entry point documents its options with `--help`. They are:

| Module (under `adversarial_endgames.`) | What it does |
|---|---|
| `{chess,draughts,xiangqi}.asle` | AS-LE |
| `{chess,draughts,xiangqi}.baselines.{mcmc,sa,rrhc,tabu,ea}` | baselines |
| `{draughts,xiangqi}.baselines.uniform`, `chess.baselines.uniform` | uniform sampling (chess: `sample` and `evaluate` subcommands) |
| `{chess,draughts,xiangqi}.density` | neighbor density of regular vs adversarial positions |
| `chess.asle_no_tb` | AS-LE without a tablebase: mistakes judged by a deeper search of the same engine |
| `draughts.validate_native_oracle` | checks `egdb_probe`'s native capture resolution against the Python reference |

Runs are long, so all of them checkpoint whenever they write results:
`--resume` continues the run of the same `--name` from its last checkpoint (or
starts it if there is none). The checkpoint holds the search state and the
random state, with one exception: AS-LE's frontier is not saved, so a resumed
AS-LE run starts its next cluster from scratch.

### On a SLURM cluster

`scripts/slurm/` holds the launchers for the experiment grids. Copy
`scripts/slurm/site.env.example` to `scripts/slurm/site.env` and fill in the
account, QoS, partition, environment activation and asset paths. Then, e.g.:

```bash
DRY_RUN=1 scripts/slurm/chess_asle.sh                 # show what would be queued
NODES=6400 REPS="base _r2 _r3" scripts/slurm/chess_asle.sh
METHODS="NS SA TS" scripts/slurm/game_runs.sh draughts
```

Each run becomes one job array whose tasks resume one after another, so runs
longer than the wall-time limit need no babysitting. Each launcher's header
lists its options. The launchers skip runs that already have a checkpoint
unless `RESUME=1` is set.

## Reproducing the paper

| Paper result | How to rerun it |
|---|---|
| Neighbor density, chess (Table 1 and its appendix) | `scripts/slurm/chess_density.sh` |
| Neighbor density, draughts and xiangqi | `scripts/slurm/game_density.sh draughts`, `... xiangqi` |
| AS-LE vs. baselines on chess (discovery comparison and node-budget sweep) | `scripts/slurm/chess_asle.sh`, `scripts/slurm/chess_baselines.sh` (Stockfish RRHC: `METHODS=RRHC_stoch_v2`), uniform sampling via `chess.baselines.uniform` |
| AS-LE vs. baselines on draughts and xiangqi | `scripts/slurm/game_runs.sh draughts`, `... xiangqi` |
| Discovery without tablebase access | `scripts/slurm/chess_asle_no_tb.sh` |
| AS-LE ablations (transform probability, stagnation restart) | `scripts/slurm/chess_ablation.sh` |
| Learned samplers (GFlowNet, PPO) | `legacy/` (see `legacy/README.md`) |
| The figures, from the runs above | `python plots/make_figures.py` (see `plots/README.md`) |
| The AS-LE ablation table | `python plots/ablation_stats.py` |

Winter's evaluation network was finetuned with Winter's public training code,
[rosenthj/WinterTraining](https://github.com/rosenthj/WinterTraining), which
mixes the discovered positions into Winter's training data as additional
datasets.

Not part of this release: the code that computes the transferability matrix
(the computed matrix is in `plots/data/`), the finetuned Winter network used
for the re-attack, the proof games and the Lichess analysis.

The search comparisons use a budget of 2,048,000 steps (2000 log steps of
1024); replicates are added with `REPS="base _r2 _r3"`. Results vary between
replicates, so expect means and min-max ranges close to the paper's rather
than identical numbers.

## Outputs

Everything is written under the repository root (or `$ADVEND_OUTPUT_ROOT`):

```
fens_v2/<setting>/<run name>/fens_<k>.csv       adversarial positions found
tensorboard/<setting>/<run name>/               scalars, e.g. val/error_percent
checkpoints/<setting>/<run name>/*.pkl          resume state
density/<setting>/{regular,adversarial}_densities.csv
fens_no_tb/<setting>/<run name>/                asle_no_tb results
```

`<setting>` names the game, engine, node budget and piece count, e.g.
`Stockfish_us__move_n400_5`, `draughts_Scan_us__move_n400_5` or
`xiangqi_Pikafish_us__move_n400_5`. These names, and the file formats, are
unchanged from the original experiments.

Budgets are counted in steps. A step is one evaluated position for AS-LE,
MH, SA and uniform sampling, and one engine query for RRHC, tabu search and
the EA. Every 1024 steps form a log step. Every `--log-frequency` log steps
(20 in all experiments), a run writes `fens_<k>.csv` with the adversarial
positions found since the last write, where k is the log step. Each CSV line
is `<FEN>, <engine move>, `. `val/error_percent` is the share of those steps
that found an adversarial position.

## Repository layout

```
src/adversarial_endgames/
  paths.py, experiment.py, run_logger.py, wdl.py   output layout, shared CLI/checkpoints, logging
  baseline_methods.py, tabu_list.py               game-independent parts of the baselines
  neighbor_density.py                             the density measurement loop
  chess/  draughts/  xiangqi/                     one package per game:
    tablebase.py  engine.py  positions.py         oracle, engine under test, position moves
    asle.py  density.py  baselines/                the experiments
scripts/setup/        asset installation (draughts, xiangqi)
scripts/slurm/        cluster launchers
tools/                the draughts and xiangqi tablebase probe servers (C++)
plots/                the paper's figures and the ablation table, from the outputs
legacy/               the earlier GFlowNet/PPO generators, kept for reproducibility
```

## Environment variables

| Variable | Default | Used for |
|---|---|---|
| `ADVEND_OUTPUT_ROOT` | repository root | where outputs go |
| `ADVEND_ENGINES_DIR` | `engines/` | chess engine binaries, by name |
| `ADVEND_SYZYGY_PATH` | none | Syzygy tables |
| `ADVEND_DRAUGHTS_ROOT` | `~/draughts` | Scan and the Kingsrow database, as laid out by the setup script |
| `ADVEND_DRAUGHTS_TABLEBASE` | `$ADVEND_DRAUGHTS_ROOT/kingsrow_wld/wld_database` | the Kingsrow database, if elsewhere |
| `ADVEND_XIANGQI_ROOT` | `~/xiangqi` | Pikafish and the DTC tables |
| `ADVEND_DRAUGHTS_NATIVE_WDL` | `1` | `0` resolves draughts captures in Python instead of in `egdb_probe` (same labels, slower) |

Command-line options override all of them.

## Data

The outputs of the paper's runs are archived at
[doi:10.5281/zenodo.25391542](https://doi.org/10.5281/zenodo.25391542):

| File | Size | Contents |
|---|---|---|
| `adversarial-endgames-data-chess.tar.xz` | 296 MB | `fens_v2/` for the 644 chess runs behind the figures |
| `adversarial-endgames-data-draughts-xiangqi.tar.xz` | 28 MB | `fens_v2/` for the 91 draughts and xiangqi runs |
| `adversarial-endgames-data-density.tar.xz` | 6 MB | `density/` for all 75 neighbor-density settings |

The archives unpack into the layout described under [Outputs](#outputs)
(about 4.3 GB unpacked), so the figures can be regenerated directly:

```bash
tar -xJf adversarial-endgames-data-chess.tar.xz
tar -xJf adversarial-endgames-data-draughts-xiangqi.tar.xz
python plots/make_figures.py --data-dir fens_v2
```

Runs are truncated at the paper's budget of 2,048,000 steps (log step 2000).

## Citation

```bibtex
@inproceedings{rosenthal2027discovery,
  title     = {Discovery of Adversarial Endgame Chess Positions},
  author    = {Rosenthal, Jonathan and Shreekumar, Ananth and Song, Ruoyu and
               Muller, Raymond and Lei, Zengxiang and Celik, Z. Berkay},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge
               Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871193}
}
```

## Acknowledgments

This material is based upon work supported by the National Science Foundation
under grant no. 2229876 and is supported in part by funds provided by the
National Science Foundation (NSF), by the Department of Homeland Security, and
by IBM. Any opinions, findings, and conclusions or recommendations expressed in
this material are those of the author(s) and do not necessarily reflect the
views of the NSF or its federal agency and industry partners.

## License

MIT; see [LICENSE](LICENSE). The vendored xiangqi tablebase prober in
`tools/xqtb/` comes from [noobpwnftw/chessdb](https://github.com/noobpwnftw/chessdb),
which is released into the public domain (Unlicense); see `tools/xqtb/README.md`.
