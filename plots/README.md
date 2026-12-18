# Figures

`make_figures.py` regenerates the paper's experiment figures from the
experiment outputs, and `ablation_stats.py` prints the AS-LE ablation table.

```bash
pip install -r plots/requirements.txt
python plots/make_figures.py                          # all figures, into figures/
python plots/make_figures.py uap-unified asle-ablation
python plots/make_figures.py --data-dir /path/to/fens_v2 --out-dir /tmp/figures
python plots/ablation_stats.py
```

Both read `$ADVEND_OUTPUT_ROOT/fens_v2` by default (the repository root's
`fens_v2/` if the variable is unset), which is where the experiments write.
`--data-dir` can be given more than once to merge several trees, e.g. your
own runs and the released data; a run present in more than one tree is taken
from the last.

## Figures

Section names refer to the extended version of the paper.

| Name | Output | In the paper |
|---|---|---|
| `uap-unified` | `uap_combined_6400.pdf` | Section 5.2, method comparison at 6400 nodes |
| | `uap_combined_lower.pdf` | More Sampling Experiments: the same at 400 to 3200 nodes |
| `uap-summary` | `uap_plots_final_{asle,mcmc,gfn,ppo,uniform}.pdf` | More Sampling Experiments: final UAP against node budget, per method |
| `engine-effectiveness` | `engine_effectiveness.pdf` | More Sampling Experiments: AS-LE per engine |
| `uap-learning` | `uap_learning_comparison.pdf` | Learning-Based Samplers |
| `asle-ablation` | `asle_ablation_{transform,restart}.pdf` | AS-LE Ablations |
| `uap-variants` | `uap_variant_{draughts,xiangqi}.pdf` | Discovery in Other Games |
| `transfer-matrix` | `transferability_matrix.pdf` | Section 5.3, transferability matrix |

The other figures in the paper (the system overview, the example positions
and the case studies) are drawings, not plots of data.

UAP (unique adversarial positions) is the number of distinct adversarial
positions a run has found after a given number of evaluations; the figures
show the first 2M. Where a setting has several replicates (run names ending
in `_r2`, `_r3`, ...), a curve is their mean with a shaded min-max band,
except in the engine-by-method grids, which plot means only because only
Stockfish has replicates there.

## Which runs each figure reads

Each method is found in a setting by its run name, as the launchers in
`scripts/slurm/` name them (see `common.py`):

- chess: AS-LE `<engine>_n<nodes>_<pieces>_novel_mutate`, MH `..._mcmc_transform`,
  uniform sampling `persimple`, and the baselines `<METHOD>_<engine>_n<nodes>_<pieces>`
  for `RRHC_stoch` (`RRHC_stoch_v2` preferred where it exists), `SA`, `EA` and `TS`;
- the learned samplers from `legacy/`: run names containing `mr` (GFlowNet) and `ppo`;
- draughts and xiangqi: `<METHOD>_<game>_<engine>_n6400_<pieces>` with `NS`
  (AS-LE), `MCMC`, `US` (uniform) and the baselines;
- ablations: `ABL_<tp|ra><value>_Stockfish_n6400_5_r<n>`. The default setting
  also counts the main-results AS-LE run as one replicate.

## Transferability matrix

`data/transfer_matrix.npy` holds the 15x15 matrix plotted in Section 5.3: the
share of the adversarial positions found for each source setting (engine and
node budget, 5 pieces) that are also adversarial for each target setting.
Computing it replays the found positions through every engine against the
Syzygy tablebases; that code is not part of this release.
