"""Baseline search methods for chess, compared against AS-LE under the same query budget.

uniform  independent random positions
mcmc     Metropolis-Hastings on the reward
sa       simulated annealing
rrhc     random-restart hill climbing (stochastic or steepest ascent)
tabu     tabu search (steepest or sampled neighborhoods)
ea       generational evolutionary algorithm

All but uniform optimize the reward in adversarial_endgames.chess.baselines.common, which
every method shares so they search the same landscape.
"""
