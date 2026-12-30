#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")"
"$py" -B v28/test28.py
"$py" -B v29/test29.py
"$py" -B v29/test_reports.py
for name in extract28 references28 scaling28 field28 subsets28; do
    PYTHONPATH=v28 "$py" -B -c "import $name"
done
PYTHONPATH=v29 "$py" -B -c 'import study29,verify29,summary29'
