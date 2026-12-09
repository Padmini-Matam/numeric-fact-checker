#!/usr/bin/env bash
# Rebuilds every generated training and test file from scratch, verifies every row,
# and checks the result is byte-for-byte identical to the files in data/.
# (The v1 training set is generated first only because the test set excludes its prompts.)
set -e
cd "$(dirname "$0")/.."
mkdir -p rebuilt
python generator.py --rows 5000  --seed 1  --out rebuilt/v1_train.csv
python generator.py --rows 600   --seed 2  --out rebuilt/test.csv         --exclude rebuilt/v1_train.csv
python generator.py --rows 8000  --seed 11 --out rebuilt/train.csv        --exclude rebuilt/test.csv
python generator.py --rows 600   --seed 31 --out rebuilt/test_layouts.csv --exclude rebuilt/test.csv --exclude rebuilt/train.csv --style v3
python generator.py --rows 12000 --seed 21 --out rebuilt/train_v3.csv     --exclude rebuilt/test.csv --exclude rebuilt/test_layouts.csv --style v3
python verify.py rebuilt/train.csv rebuilt/test.csv rebuilt/test_layouts.csv rebuilt/train_v3.csv
for f in test.csv train.csv test_layouts.csv train_v3.csv; do
  cmp "rebuilt/$f" "data/$f" && echo "$f identical"
done
