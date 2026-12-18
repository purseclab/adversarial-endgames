import os.path

import chess
import chess.engine
from typing import Tuple


engine_instance = None
_uci_separate = False


def get_engine_instance(engine_name: str = "Winter", eval_engine_path: str = os.path.join("..", "engines"), tt_size=1):
    path = os.path.join(eval_engine_path, engine_name)
    engine_instance = chess.engine.SimpleEngine.popen_uci(path)
    if "lc0" not in engine_name.lower():
        engine_instance.configure({"Hash": tt_size})
    return engine_instance


def initialize_engine(engine_name: str = "Winter", eval_engine_path: str = os.path.join("..", "engines"),
                      uci_separate=False):
    global engine_instance
    global _uci_separate
    # Initialize the engine only once per process
    if engine_instance is None:
        print(f"Loading {engine_name}")
        path = os.path.join(eval_engine_path, engine_name)
        engine_instance = chess.engine.SimpleEngine.popen_uci(path)
        _uci_separate = uci_separate
        if uci_separate and "lc0" not in engine_name.lower():
            engine_instance.configure({"Hash": 1})
    return engine_instance


def close_engine():
    global engine_instance
    if engine_instance is not None:
        engine_instance.quit()


def evaluate_board(board: chess.Board, depth: int = 10, nodes: int = None, limit=None)\
        -> Tuple[chess.Board, chess.Move]:
    global engine_instance
    global _uci_separate
    if engine_instance is None:
        initialize_engine()
    if limit is None:
        if nodes is not None:
            limit = chess.engine.Limit(nodes=nodes)
        else:
            limit = chess.engine.Limit(depth=depth)
    try:
        # Run the engine analysis with the specified depth
        result = engine_instance.play(board, limit, game=object()) if _uci_separate else engine_instance.play(board, limit)

        # Return the suggested move in UCI format
        return board, result.move
    except Exception as e:
        # Return an error message if something goes wrong
        print(e)
        return board, None


def engine_eval(board, engine, nodes):
    limit = chess.engine.Limit(nodes=nodes)
    try:
        # Run the engine analysis with the specified depth
        result = engine.play(board, limit, game=board)

        # Return the suggested move in UCI format
        return board, result.move
    except Exception as e:
        # Return an error message if something goes wrong
        print(f"Failed to find move for {board.fen()}")
        print(e)
        return board, None