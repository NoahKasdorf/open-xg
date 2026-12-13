#!/bin/sh
# ./run.sh <command>   (on Windows, run it in Git Bash)
#   all        everything, in order: download, data, models, evaluate
#   download   fetch the StatsBomb files into data/raw/
#   data       build data/shots.parquet from data/raw/
#   features   rebuild the features and shots table only
#   models     train and calibrate every model, the 360 study included
#   evaluate   score every model on test and write results/
set -eu
cd "$(dirname "$0")"  # always run from the repo root, so `import src` works
PY="${PY:-$(command -v python || command -v python3 || true)}"
[ -n "$PY" ] || { echo "no python found: activate your virtual environment first" >&2; exit 1; }

models() {
  "$PY" -m src.model && "$PY" -m src.gradient_boosting && "$PY" -m src.study360.temporal
}

case "${1:-}" in
  all)      "$PY" -m src.data.download && "$PY" -m src.data.build && models && "$PY" -m src.evaluate --test ;;
  download) "$PY" -m src.data.download ;;
  data)     "$PY" -m src.data.build ;;
  features) "$PY" -m src.data.build --features-only ;;
  models)   models ;;
  evaluate) "$PY" -m src.evaluate --test ;;
  *)        sed -n '2,8p' "$0" | cut -c3- ; exit 1 ;;
esac
