#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")"
"$py" -B -m unittest v12.test_pairs v12.test_anchor
"$py" -B -m unittest v12.bodym.test_views
