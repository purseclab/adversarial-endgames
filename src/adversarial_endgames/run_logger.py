"""Result output for a single run: TensorBoard scalars plus CSV files of adversarial positions.

Each results write produces <fens dir>/<setting>/<name>/fens_<k>.csv with one
"<fen>, <engine move>, " line per adversarial position found since the
previous write (the move is "illegal" when the engine returned none), and
the scalar val/error_percent: adversarial positions as a percentage of the
steps in the interval.
"""

import os

from torch.utils.tensorboard import SummaryWriter

from adversarial_endgames.experiment import log_interval
from adversarial_endgames.paths import output_dir


class RunLogger:
    def __init__(self, setting, name, fens_dir="fens_v2"):
        self.writer = SummaryWriter(output_dir("tensorboard", setting, name))
        self.fens_path = os.path.join(fens_dir, setting, name)

    def scalar(self, tag, value, log_step):
        self.writer.add_scalar(tag, value, log_step)

    def save_fens(self, rows, log_step):
        """Write (fen, move) rows to fens_<log_step>.csv; nothing is written for no rows."""
        if not rows:
            return
        path = output_dir(self.fens_path)
        with open(os.path.join(path, f"fens_{log_step}.csv"), "w") as f:
            for fen, move in rows:
                f.write(f"{fen}, {move}, \n")

    def log_adversarial(self, rows, log_step, log_frequency, num_win_to_loss=None, extra_scalars=None):
        """Record one interval's adversarial positions and summary scalars.

        rows: (fen, move string) per adversarial position.
        num_win_to_loss: how many of them turned a win into a loss (logged as
            val/win_to_loss_percent when given).
        extra_scalars: method-specific diagnostics, logged under their own tags.
        """
        extra_scalars = extra_scalars or {}
        steps = log_interval(log_frequency)
        for tag, value in extra_scalars.items():
            self.scalar(tag, value, log_step)
        error_percent = 100.0 * len(rows) / steps
        self.scalar("val/error_percent", error_percent, log_step)
        if num_win_to_loss is not None:
            self.scalar("val/win_to_loss_percent", 100.0 * num_win_to_loss / steps, log_step)
        self.save_fens(rows, log_step)

        extras = "".join(f", {tag}={value:.4g}" for tag, value in extra_scalars.items())
        print(f"log step {log_step}: {len(rows)} adversarial ({error_percent:.2f}%){extras}")

    def close(self):
        self.writer.close()
