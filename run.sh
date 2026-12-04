#!/usr/bin/env bash
# run.sh: start the website locally (macOS / Linux), using the models in models/
#
# Usage:
#   ./run.sh --install    # first time: create venv/ and install requirements.txt
#   ./run.sh              # start the website at http://localhost:8000
#   ./run.sh --train      # retrain the baseline models (needs moe/requirements-train.txt and data/train.csv)
#   ./run.sh --no-test --no-site --no-api
#   ./run.sh --help
#
# The API (:8001) and tests run only if serving/requirements.txt is installed.
# Logs: site.log, api.log
# Stop: pkill -f 'serve_site.py|serving/api.py'

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

INSTALL=0; TRAIN=0; TEST=1; SITE=1; API=1
for a in "$@"; do case "$a" in
  --install) INSTALL=1;;
  --train) TRAIN=1;;
  --no-test) TEST=0;;
  --no-site) SITE=0;;
  --no-api) API=0;;
  --help|-h) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
  *) echo "Unknown option: $a (try --help)"; exit 1;;
esac; done

# scikit-learn 1.9.1 (needed by the saved models) supports Python 3.11 to 3.14
py_ok() { "$1" -c 'import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 14)))' >/dev/null 2>&1; }

if [ "$INSTALL" -eq 1 ]; then
  if [ ! -x venv/bin/python ]; then
    BASE=""
    for c in python3 python3.14 python3.13 python3.12 python3.11; do
      if command -v "$c" >/dev/null 2>&1 && py_ok "$c"; then BASE="$c"; break; fi
    done
    [ -n "$BASE" ] || { echo "Python 3.11 to 3.14 is required. Install it from https://www.python.org/downloads/"; exit 1; }
    echo "== Creating venv/ with $($BASE --version)"
    "$BASE" -m venv venv
  fi
  echo "== Installing requirements.txt into venv/"
  venv/bin/python -m pip install -q --upgrade pip
  venv/bin/python -m pip install -q -r requirements.txt
fi

PY=python3
[ -x venv/bin/python ] && PY=venv/bin/python
py_ok "$PY" || { echo "$PY is $($PY --version 2>&1). Python 3.11 to 3.14 is required."; echo "Delete venv/ if it exists, install a supported Python, then run: ./run.sh --install"; exit 1; }
$PY -c "import numpy, scipy, sklearn, joblib" 2>/dev/null \
  || { echo "Missing dependencies. Run: ./run.sh --install"; exit 1; }
echo "== Using $($PY --version)"

has() { $PY -c "import $1" >/dev/null 2>&1; }

if [ "$TRAIN" -eq 1 ]; then
  has pandas || { echo "Training needs more packages: $PY -m pip install -r moe/requirements-train.txt"; exit 1; }
  [ -f data/train.csv ] || { echo "data/train.csv not found, cannot train."; exit 1; }
  echo "== Training baseline models"
  $PY scripts/train_baseline.py
fi

if [ "$TEST" -eq 1 ]; then
  if has pandas; then
    CSV=data/test.csv
    [ -f "$CSV" ] || CSV=data/sample_test.csv
    echo "== Testing on example texts and $CSV"
    mkdir -p serving/results
    $PY serving/evaluate_examples.py
    $PY serving/predict.py --csv "$CSV" --model lr --out serving/results
  else
    echo "== Skipping tests (optional; install with: $PY -m pip install -r serving/requirements.txt)"
  fi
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
    nohup $PY scripts/serve_site.py > site.log 2>&1 &
    wait_for http://127.0.0.1:8000 || { echo "Website did not start. See site.log"; exit 1; }
    echo "   http://localhost:8000"
  fi
fi

if [ "$API" -eq 1 ]; then
  if ! has fastapi || ! has uvicorn || ! has pandas || ! has langchain_core; then
    echo "== Skipping API (optional; install with: $PY -m pip install -r serving/requirements.txt)"
  elif port_busy 8001; then
    echo "== Port 8001 is already in use, not starting the API"
  else
    echo "== Starting API"
    nohup $PY serving/api.py > api.log 2>&1 &
    wait_for http://127.0.0.1:8001/health || { echo "API did not start. See api.log"; exit 1; }
    echo "   http://localhost:8001/docs"
  fi
fi

echo "== Done. Stop with: pkill -f 'serve_site.py|serving/api.py'"
