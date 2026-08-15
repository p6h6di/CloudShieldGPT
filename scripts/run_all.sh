#!/usr/bin/env bash
# Full CloudShieldGPT++ pipeline, stage by stage.
#
#   bash scripts/run_all.sh              # everything
#   bash scripts/run_all.sh --quick      # reduced budgets for a fast sanity run
#
# Stages are independent and re-runnable; each writes to artifacts/.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
THREADS=${THREADS:-$(nproc)}
QUICK=""
EXTRA_DET=""
EXTRA_PRED=""
EXTRA_RL=""
EVENTS=6000

if [[ "${1:-}" == "--quick" ]]; then
  QUICK="--records 300000"
  EXTRA_DET="--epochs 2"
  EXTRA_PRED="--epochs 3"
  EXTRA_RL="--episodes 800"
  EVENTS=1500
  echo ">> quick mode: reduced dataset and training budgets"
fi

mkdir -p artifacts/results

echo "== 1/5  corpus, topology and campaigns =========================="
$PY scripts/01_build_corpus.py --force $QUICK | tee artifacts/results/01_build.log | grep -E '^\['

echo "== 2/5  next-target prediction + Graph-RAG ======================"
$PY scripts/03_train_prediction.py --threads "$THREADS" $EXTRA_PRED | tee artifacts/results/03_pred.log

echo "== 3/5  autonomous response policy + scaling benchmark ========="
$PY scripts/04_train_response.py --threads "$THREADS" $EXTRA_RL | tee artifacts/results/04_rl.log

echo "== 4/5  detection: system, baselines, ablations ================"
$PY scripts/02_train_detection.py --threads "$THREADS" $EXTRA_DET | tee artifacts/results/02_train.log

echo "== 5/5  aggregate evaluation ==================================="
$PY scripts/05_evaluate.py --events "$EVENTS" --threads "$THREADS" | tee artifacts/results/05_eval.log

echo
echo "done. see RESULTS.md, artifacts/results/ and artifacts/figures/"
echo "live dashboard:  $PY -m cloudshield.api.server"
