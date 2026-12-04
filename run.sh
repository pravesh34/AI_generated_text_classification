#!/usr/bin/env bash
# run.sh: start the API and web UI locally, using the models in models/
#
# Usage:
#   ./run.sh              # check, then start website (:8000), API (:8001), Streamlit (:8501)
#   ./run.sh --install    # install dependencies into venv/ first
#   ./run.sh --train      # retrain the baseline models (needs data/train.csv; overwrites models/*.pkl)
#   ./run.sh --no-test --no-site --no-api --no-ui
#   ./run.sh --help
#
# Logs: site.log, api.log, streamlit.log
# Stop: pkill -f 'serve_site.py|serving/api.py|streamlit run app/app.py'

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

INSTALL=0; TRAIN=0; TEST=1; SITE=1; API=1; UI=1
for a in "$@"; do case "$a" in
  --install) INSTALL=1;;
  --train) TRAIN=1;;
  --no-test) TEST=0;;
  --no-site) SITE=0;;
  --no-api) API=0;;
  --no-ui) UI=0;;
  --help|-h) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
  *) echo "Unknown option: $a (try --help)"; exit 1;;
esac; done

if [ "$INSTALL" -eq 1 ]; then
  echo "== Installing dependencies into venv/"
  [ -x venv/bin/python ] || python3 -m venv venv
  venv/bin/python -m pip install -q --upgrade pip
  venv/bin/python -m pip install -q -r requirements.txt "langchain-core>=0.3" "fastapi>=0.110" uvicorn httpx
fi

PY=python3
[ -x venv/bin/python ] && PY=venv/bin/python
$PY -c "import numpy, scipy, sklearn, joblib, pandas, streamlit, fastapi, uvicorn, httpx, langchain_core" \
  || { echo "Missing dependencies. Run: ./run.sh --install"; exit 1; }
echo "== Using $($PY --version)"

if [ "$TRAIN" -eq 1 ]; then
  [ -f data/train.csv ] || { echo "data/train.csv not found, cannot train."; exit 1; }
  echo "== Training baseline models"
  $PY scripts/train_baseline.py
fi

if [ "$TEST" -eq 1 ]; then
  CSV=data/test.csv
  [ -f "$CSV" ] || CSV=data/sample_test.csv
  echo "== Testing on example texts and $CSV"
  mkdir -p serving/results
  $PY serving/evaluate_examples.py
  $PY serving/predict.py --csv "$CSV" --model lr --out serving/results
fi

port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

wait_for() {
  for _ in $(seq 1 30); do
    curl -fs "$1" >/dev/null 2>&1 && return 0
    sleep 1
  done
  return 1
}

if [ "$SITE" -eq 1 ]; then
  if port_busy 8000; then
    echo "== Port 8000 is already in use, not starting the website"
  else
    echo "== Starting website"
    mkdir -p web/api/models && cp -R models/. web/api/models/
    nohup $PY scripts/serve_site.py > site.log 2>&1 &
    wait_for http://127.0.0.1:8000 || { echo "Website did not start. See site.log"; exit 1; }
    echo "   http://localhost:8000"
  fi
fi

if [ "$API" -eq 1 ]; then
  if port_busy 8001; then
    echo "== Port 8001 is already in use, not starting the API"
  else
    echo "== Starting API"
    nohup $PY serving/api.py > api.log 2>&1 &
    wait_for http://127.0.0.1:8001/health || { echo "API did not start. See api.log"; exit 1; }
    echo "   http://localhost:8001/docs"
  fi
fi

if [ "$UI" -eq 1 ]; then
  if port_busy 8501; then
    echo "== Port 8501 is already in use, not starting the UI"
  else
    echo "== Starting web UI"
    nohup $PY -m streamlit run app/app.py --server.port 8501 --server.headless true > streamlit.log 2>&1 &
    wait_for http://127.0.0.1:8501 || { echo "UI did not start. See streamlit.log"; exit 1; }
    echo "   http://localhost:8501"
  fi
fi

echo "== Done"
