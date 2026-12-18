# Script to help with code evaluation
import os

import config
from chess_utils import open_egtb, tensor_to_board, tb_probe_wdl
from chess_env import MoveEnv


def gen_fens(model, env, iterations, count, legal_margin=100, iteration_step_size=20):
    if isinstance(env, MoveEnv):
        raise NotImplementedError
    if config.tablebase is None:
        open_egtb()

    num_pieces = env.num_pieces
    weighted = "uniform" if env.reward_balance == 0 else "weighted"
    fen_path = os.path.join("..", "fens_uniform", f"{weighted}_{num_pieces}")
    if not os.path.exists(fen_path):
        os.makedirs(fen_path)
    iteration = 0
    while iteration < iterations:
        iteration += iteration_step_size
        states = model.sample_terminating_states(env, count + legal_margin)
        fens = list()
        board_tensor = states.tensor
        for idx in range(board_tensor.shape[0]):
            board = tensor_to_board(board_tensor[idx])
            if not board.is_valid() or board.is_game_over():
                continue
            fens.append((board.fen(), tb_probe_wdl(board)))
            if len(fens) >= count:
                break

        with open(os.path.join(fen_path, f"fens_{iteration}.csv"), 'w') as f:
            for fen in fens:
                f.write(f"{fen[0]}, {fen[1]}, \n")
