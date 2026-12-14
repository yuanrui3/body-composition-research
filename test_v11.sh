#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")"
"$py" -B -m unittest v11.upper.test_upper
"$py" -B -m unittest v11.walk.test_transfer
"$py" -B -m unittest v11.noise.test_noise
"$py" -B -m unittest subgroup_nhanes.test_audit subgroups.test_images
