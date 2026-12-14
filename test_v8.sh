#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")/v8"
exec "$py" -B -m unittest bodym_tests pooling_tests uncertainty_tests experiment_tests compare_tests auxiliary_tests
