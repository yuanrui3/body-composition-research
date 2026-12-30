#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")"
"$py" -B v27/test27.py
"$py" -B v27/test_reports.py
for name in baseline extract27 resolution compare27 summary27; do
    PYTHONPATH=v27 "$py" -B -c "import $name"
done
