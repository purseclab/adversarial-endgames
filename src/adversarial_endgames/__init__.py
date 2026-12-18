"""Search for positions where a game engine blunders, checked against endgame tablebases.

Every position a search method generates is scored by an *oracle*: the engine
under test picks a move at a fixed node budget, and an endgame tablebase says
whether that move throws away the game-theoretic outcome (win -> draw/loss,
or draw -> loss). Positions where it does are "adversarial" (the engine is
"fooled"). The methods differ only in how they choose the next position to
query, so they are compared by how many adversarial positions they find per
oracle query.

Package layout (one sub-package per game, identical structure in each):

    <game>.rules          board representation / FEN helpers (draughts, xiangqi)
    <game>.tablebase      the ground-truth oracle (Syzygy / Kingsrow / chessdb DTC)
    <game>.engine         the engine under test (UCI / Hub)
    <game>.positions      random positions, proposal kernel, neighborhoods, blunder check
    <game>.asle           AS-LE, the proposed method
    <game>.density        neighbor-density measurement (are blunders clustered?)
    <game>.baselines.*    uniform, mcmc (Metropolis-Hastings), sa, rrhc, tabu, ea

Every runnable module is launched with
``python -m adversarial_endgames.<game>.<module> --help``. Shared plumbing
lives in ``paths`` (input/output locations), ``experiment`` (CLI arguments,
checkpoints) and ``run_logger`` (TensorBoard and FEN CSV output).
"""
