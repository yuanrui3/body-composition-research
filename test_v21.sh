#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")"
for test in v16/test_study.py v18/test_models.py v19/test_stable.py v20/test20.py v21/test21.py; do
    "$py" -B "$test"
done
"$py" -B v21/test_reports.py
"$py" -B v21/summary.py --check
