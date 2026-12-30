#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")"
for version in 22 23 24 25 26; do
    "$py" -B "v$version/test$version.py"
    "$py" -B "v$version/predict$version.py" --help >/dev/null
done
"$py" -B v26/test_reports.py
