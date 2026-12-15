#!/bin/bash
# Re-runs the experiments behind our presentation and keeps every real output
# (training log, summary.json, evaluation.png) so the slides can use real results.
#
# Run from the repo root (rl-2048-project) with the venv active:
#   bash run_part.sh kayzin           # all 3 seeds (42 7 123), one after another
#   bash run_part.sh kayzin 42        # only seed 42
# Faster: open 3 terminals and run one seed in each (each run uses 1 CPU core):
#   bash run_part.sh kayzin 42   |   bash run_part.sh kayzin 7   |   bash run_part.sh kayzin 123
# If it stops, run the same command again: finished runs are skipped.
#
# parts: kayzin  = DQN, Double DQN, cosine, softmax, best combo, Q-bias, baselines, unit tests
#        uihyeon = REINFORCE, A2C, A2C N=5, A2C no entropy, A2C + strategic reward
#        sandi   = MLP + log2, strategic reward, strategic reward + MLP
set -u
PART="${1:?usage: bash run_part.sh kayzin|uihyeon|sandi [seeds]}"
SEEDS="${2:-42 7 123}"
SHORT="${SHORT_STEPS:-20000}"     # course default
LONG="${LONG_STEPS:-100000}"
OUT="results_${PART}"
mkdir -p "$OUT/configs"
LOG="$OUT/progress.log"
EP=""
if [ -n "${EVAL_EPISODES:-}" ]; then EP="--episodes $EVAL_EPISODES"; fi

note() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
mean_of() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('mean_score', d.get('mean_predicted_q', '?')))" "$1" 2>/dev/null; }

# train + evaluate one run.  usage: run <tag> <config.json> <seed> <steps> [N_STEPS ENTROPY_COEF]
run() {
  local tag=$1 cfg=$2 seed=$3 steps=$4 nst=${5:-} ent=${6:-}
  local name="${tag}_s${seed}_${steps}"
  local dir="$OUT/$name"
  if [ -f "${dir}_eval/summary.json" ]; then note "skip  $name (already done)"; return 0; fi
  rm -rf "$dir" "${dir}_eval"
  local c="$OUT/configs/${name}.json"
  python3 - "$cfg" "$seed" "$steps" "$c" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["seed"] = int(sys.argv[2])
d["total_steps"] = int(sys.argv[3])
d["checkpoint_every"] = max(int(sys.argv[3]), 5000)
json.dump(d, open(sys.argv[4], "w"), indent=2)
PY
  note "train $name"
  if [ -n "$nst" ]; then
    python3 - "$nst" "$ent" "$c" "$dir" > "$dir.train.log" 2>&1 <<'PY'
import runpy, sys
import agents.student_agent as sa
sa.StudentAgent.N_STEPS = int(sys.argv[1])
sa.StudentAgent.ENTROPY_COEF = float(sys.argv[2])
sys.argv = ["train.py", "--config", sys.argv[3], "--output", sys.argv[4]]
runpy.run_path("train.py", run_name="__main__")
PY
  else
    python3 train.py --config "$c" --output "$dir" > "$dir.train.log" 2>&1
  fi
  if [ ! -f "$dir/final.pt" ]; then note "FAILED training $name (see $dir.train.log)"; return 0; fi
  python3 evaluate.py --checkpoint "$dir/final.pt" --output "${dir}_eval" $EP > "${dir}_eval.log" 2>&1
  if [ -f "${dir}_eval/summary.json" ]; then
    note "done  $name  mean score $(mean_of "${dir}_eval/summary.json")"
  else
    note "FAILED evaluation $name (see ${dir}_eval.log)"
  fi
}

lookahead() {  # usage: lookahead <run name>
  local dir="$OUT/$1"
  if [ -f "${dir}_lookahead/summary.json" ] || [ ! -f "$dir/final.pt" ]; then return 0; fi
  rm -rf "${dir}_lookahead"
  note "lookahead $1"
  python3 evaluate_lookahead.py --checkpoint "$dir/final.pt" --output "${dir}_lookahead" $EP > "${dir}_lookahead.log" 2>&1
  note "done  lookahead $1  mean score $(mean_of "${dir}_lookahead/summary.json")"
}

qbias() {  # usage: qbias <run name>
  local dir="$OUT/$1"
  if [ -f "${dir}_qbias/q_bias_summary.json" ] || [ ! -f "$dir/final.pt" ]; then return 0; fi
  rm -rf "${dir}_qbias"
  note "q-bias $1"
  python3 measure_q_bias.py --checkpoint "$dir/final.pt" --output "${dir}_qbias" ${EVAL_EPISODES:+--episodes $EVAL_EPISODES} > "${dir}_qbias.log" 2>&1
}

note "=== part $PART, seeds: $SEEDS ==="
case "$PART" in
  kayzin)
    case " $SEEDS " in *" 42 "*)
      note "unit tests"
      python3 -m unittest discover -s tests -v > "$OUT/unit_tests.log" 2>&1
      note "unit tests: $(tail -n 1 "$OUT/unit_tests.log")"
      for b in random greedy; do
        if [ ! -f "$OUT/baseline_${b}_eval/summary.json" ]; then
          rm -rf "$OUT/baseline_${b}_eval"
          python3 evaluate.py --baseline "$b" --output "$OUT/baseline_${b}_eval" $EP > "$OUT/baseline_${b}_eval.log" 2>&1
          note "done  baseline $b  mean score $(mean_of "$OUT/baseline_${b}_eval/summary.json")"
        fi
      done ;;
    esac
    for steps in "$SHORT" "$LONG"; do
      for seed in $SEEDS; do
        for t in dqn_standard ddqn_linear ddqn_cosine ddqn_softmax; do run "$t" "configs/$t.json" "$seed" "$steps"; done
      done
    done
    for seed in $SEEDS; do
      run strategic_ddqn_softmax configs/strategic_ddqn_softmax.json "$seed" "$LONG"
      qbias "dqn_standard_s${seed}_${LONG}"
      qbias "ddqn_linear_s${seed}_${LONG}"
      lookahead "strategic_ddqn_softmax_s${seed}_${LONG}"
    done ;;
  uihyeon)
    for steps in "$SHORT" "$LONG"; do
      for seed in $SEEDS; do
        run reinforce configs/reinforce.json "$seed" "$steps"
        run a2c configs/student.json "$seed" "$steps"
        run a2c_n5 configs/student.json "$seed" "$steps" 5 0.01
        run a2c_ent0 configs/student.json "$seed" "$steps" 20 0
        run a2c_strategic configs/student_strategic.json "$seed" "$steps"
      done
    done
    for seed in $SEEDS; do
      lookahead "a2c_s${seed}_${LONG}"
      lookahead "a2c_strategic_s${seed}_${LONG}"
    done ;;
  sandi)
    for steps in "$SHORT" "$LONG"; do
      for seed in $SEEDS; do
        for t in dqn_mlp strategic_dqn strategic_ddqn_mlp; do run "$t" "configs/$t.json" "$seed" "$steps"; done
      done
    done
    for seed in $SEEDS; do lookahead "strategic_dqn_s${seed}_${LONG}"; done ;;
  *) echo "unknown part: $PART (use kayzin, uihyeon or sandi)"; exit 1 ;;
esac
note "=== finished part $PART, seeds: $SEEDS ==="
note "When every terminal is finished, zip the results (model files are left out):"
note "    zip -r ${OUT}.zip ${OUT} -x '*.pt'"
