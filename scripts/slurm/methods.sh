# Method and game tables shared by the launchers and job_pack.sh (sourced, not run).

# Arguments every search run gets, so the protocol is explicit in the launch:
# one log step = 1024 steps, results written every 20 log steps, no burn-in.
RUN_ARGS=(--log-frequency 20 --burn-in 0)

# Budget of every search run: 2,048,000 steps (= 100 x 20 x 1024), an exact
# multiple of the log interval, so results land in fens_20.csv ... fens_2000.csv.
BUDGET="${BUDGET:-2048000}"

# method_args <method label>: sets METHOD_MODULE (under adversarial_endgames.<game>.) and
# METHOD_ARGS for one of the method labels used in run names:
#   NS          AS-LE with the paper's random-walk discovery step
#   NSU         AS-LE with uniform discovery
#   SA RRHC_stoch RRHC_steep TS EA MCMC US   the baselines
# RRHC_stoch_v2 is RRHC_stoch under the run name of the chess paper runs.
method_args () {
  case "$1" in
    NS)            METHOD_MODULE=asle;    METHOD_ARGS=(--discovery walk) ;;
    NSU)           METHOD_MODULE=asle;    METHOD_ARGS=(--discovery uniform) ;;
    SA)            METHOD_MODULE=baselines.sa;    METHOD_ARGS=() ;;
    RRHC_stoch|RRHC_stoch_v2)
                   METHOD_MODULE=baselines.rrhc;  METHOD_ARGS=(--mode stochastic --patience 1024) ;;
    RRHC_steep)    METHOD_MODULE=baselines.rrhc;  METHOD_ARGS=(--mode steepest --patience 1) ;;
    TS)            METHOD_MODULE=baselines.tabu;  METHOD_ARGS=(--mode steepest --tabu-tenure 50) ;;
    EA)            METHOD_MODULE=baselines.ea;    METHOD_ARGS=(--population-size 64 --elite-count 4
                                                               --tournament-size 4 --crossover-rate 0.8
                                                               --mutation-rate 0.3) ;;
    MCMC)          METHOD_MODULE=baselines.mcmc;  METHOD_ARGS=() ;;
    US)            METHOD_MODULE=baselines.uniform; METHOD_ARGS=() ;;
    *)             echo "unknown method '$1'" >&2; return 1 ;;
  esac
  METHOD_ARGS+=(--budget "$BUDGET")
}

# game_label <draughts|xiangqi>: the game-and-engine part of run and setting names.
game_label () {
  case "$1" in
    draughts) echo draughts_Scan ;;
    xiangqi)  echo xiangqi_Pikafish ;;
    *)        echo "unknown game '$1' (expected draughts or xiangqi)" >&2; return 1 ;;
  esac
}

# game_setting <game> <nodes> <pieces>: the output directory name of a setting.
game_setting () { echo "$(game_label "$1")_us__move_n$2_$3"; }

# game_cache_mb <game> <pieces>: tablebase probe cache per run. The whole 2-7
# piece Kingsrow database is under 5 GB; the <=6 piece xiangqi tables are ~21 GB.
game_cache_mb () {
  case "$1" in
    draughts) echo 8192 ;;
    xiangqi)  if [ "$2" -ge 6 ]; then echo 24576; else echo 4096; fi ;;
  esac
}
