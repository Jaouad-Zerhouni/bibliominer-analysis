#!/bin/sh
# Regenerates the parity fixtures: the synthetic corpus and the edge cases
# (committed), and real corpora when given (never committed: fixtures/real_<name>).
#   sh tools/fixtures.sh [real_corpus.csv ...]
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
"$PY" tools/make_option_inputs.py
"$PY" tools/make_fixtures.py
"$PY" tools/make_edge_corpus.py
"$PY" tools/make_fixtures.py tests/testthat/fixtures/edge_cases.csv tests/testthat/fixtures/edge --no-check
for csv in "$@"; do
  name=$(basename "$csv" .csv)
  "$PY" tools/make_fixtures.py "$csv" "tests/testthat/fixtures/real_$name"
done
