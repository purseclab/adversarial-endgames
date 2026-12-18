# Legacy: GFlowNet and PPO generators (chess only)

This directory is a snapshot of the project's first approach: generating
adversarial chess positions with a trained generator. It is **not used** by
the AS-LE search or by any of the baselines in `src/adversarial_endgames`. It is kept so that
earlier GFlowNet/PPO results can be reproduced.

| File | Contents |
|---|---|
| `main.py` | entry point: GFlowNet training (`torchgfn`), the uniform samplers, PPO |
| `train.py` | GFlowNet training loop |
| `chess_env.py` | GFlowNet environments (`MoveEnv`, `OutcomeEnv`, `ChessEnv`) |
| `rl.py`, `mygym.py` | PPO (`stable-baselines3`) environment and training |
| `fen_generator.py` | sampling positions from a trained GFlowNet |
| `models/` | policy networks; `pretrained/` holds the evaluation network loaded by `--experiment outcome` |
| `chess_utils.py`, `evaluate.py`, `config.py`, `log_writer.py`, `utils.py`, `uniform_sampler.py` | this code's own copies of the shared helpers |

Run it from this directory, so the `..`-relative output paths (`../tensorboard`,
`../fens_v2`, `../checkpoints`, `../engines`) resolve to the repository root as before:

```bash
cd legacy
python main.py --help
```

The uniform-sampling baseline that used to be reached through
`main.py --gen-uniform-simple / --gen-uniform-legal / --uniform-on-engine` is
now `python -m adversarial_endgames.chess.baselines.uniform` (see the top-level README). It
writes the same files.

Extra dependencies beyond `requirements.txt`: `torchgfn`, `gymnasium`,
`stable-baselines3`. `slurm_job.sh` is the original SLURM job script for this code.
