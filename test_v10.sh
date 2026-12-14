#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")/v10"
py="${BODY_PYTHON:-python3}"
"$py" -B -m unittest test_v10
(cd walk && "$py" -B -m unittest test_walk)
(cd change && "$py" -B -m unittest test_change test_mosaic)
