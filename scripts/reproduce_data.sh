#!/usr/bin/env bash
# Rebuilds the exact training and test files from scratch and checks them.
# The v1 training set is generated first only because the test set excludes its prompts.
set -e
cd "$(dirname "$0")/.."
mkdir -p rebuilt
python generator.py --rows 5000 --seed 1  --out rebuilt/v1_train.csv
python generator.py --rows 600  --seed 2  --out rebuilt/test.csv  --exclude rebuilt/v1_train.csv
python generator.py --rows 8000 --seed 11 --out rebuilt/train.csv --exclude rebuilt/test.csv
python verify.py rebuilt/train.csv rebuilt/test.csv
cmp rebuilt/test.csv  data/test.csv  && echo "test.csv identical"
cmp rebuilt/train.csv data/train.csv && echo "train.csv identical"
