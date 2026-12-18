"""Game-independent pieces of the baseline methods: acceptance rules, selection, and their CLI options."""

import math
import random

# --- Simulated annealing -------------------------------------------------------

def sa_accept(current_reward, proposal_reward, temperature):
    """Always accept an improvement; accept a worse proposal with probability exp(delta / T)."""
    if proposal_reward >= current_reward:
        return True
    if temperature <= 0.0:
        return False
    return random.random() < math.exp((proposal_reward - current_reward) / temperature)


def temperature_at(step, args):
    """Exponential cooling: T(step) = max(T_min, T_init * decay**step)."""
    return max(args.min_temperature, args.initial_temperature * (args.temperature_decay ** step))


def add_temperature_args(parser):
    parser.add_argument("--initial-temperature", type=float, default=50.0,
                        help="Initial temperature, on the order of typical reward differences between "
                             "neighbors: with --reward-fool 125, a non-adversarial neighbor of an adversarial "
                             "position is accepted with probability exp(-125/50) ~ 8%% early on.")
    parser.add_argument("--min-temperature", type=float, default=1e-3,
                        help="Temperature floor, so the chain never freezes completely.")
    parser.add_argument("--temperature-decay", type=float, default=0.999_995,
                        help="Per-step decay factor: T halves every ~138k steps and is near zero by 2M.")
    return parser


# --- Random-restart hill climbing ------------------------------------------------

def add_rrhc_args(parser, steepest_sweep_size):
    parser.add_argument("--mode", choices=["stochastic", "steepest"], default="stochastic",
                        help=f"stochastic: one random neighbor per step (1 query); steepest: the whole "
                             f"neighborhood per step ({steepest_sweep_size} queries).")
    parser.add_argument("--patience", type=int, default=1024,
                        help="Steps without strict improvement before restarting. A steepest step is a full "
                             "sweep, so --patience 1 there is roughly comparable to 1024 stochastic steps.")
    return parser


# --- Tabu search -----------------------------------------------------------------

def add_tabu_args(parser, steepest_sweep_size, default_candidates):
    parser.add_argument("--mode", choices=["steepest", "stochastic"], default="steepest",
                        help=f"steepest: the whole neighborhood per step ({steepest_sweep_size} queries); "
                             f"stochastic: --candidates random proposals per step.")
    parser.add_argument("--tabu-tenure", type=int, default=50,
                        help="Number of most recently visited positions that are tabu.")
    parser.add_argument("--candidates", type=int, default=default_candidates,
                        help="Proposals scored per step in stochastic mode.")
    return parser


# --- Evolutionary algorithm --------------------------------------------------------

def tournament_select(population, fitnesses, tournament_size):
    """The fittest of tournament_size distinct random individuals."""
    entrants = random.sample(range(len(population)), min(tournament_size, len(population)))
    return population[max(entrants, key=lambda index: fitnesses[index])]


def add_ea_args(parser):
    parser.add_argument("--population-size", type=int, default=64,
                        help="Individuals per generation; one query each.")
    parser.add_argument("--elite-count", type=int, default=4,
                        help="Fittest individuals carried over unchanged each generation.")
    parser.add_argument("--tournament-size", type=int, default=4,
                        help="Individuals per tournament; larger means stronger selection pressure.")
    parser.add_argument("--crossover-rate", type=float, default=0.8,
                        help="Probability that an offspring is a crossover rather than a parent copy.")
    parser.add_argument("--mutation-rate", type=float, default=0.3,
                        help="Probability that an offspring is then mutated by the proposal kernel.")
    return parser
