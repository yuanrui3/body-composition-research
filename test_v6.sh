#!/bin/sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${BODY_PYTHON:-python3}"
cd "$(dirname "$0")/v6"
"$py" -B make_onnx.py
"$py" -B -m unittest album_tests anatomy_tests angles_tests calibration_tests face_tests field_cohort_tests field_tests fusion_tests guard_tests multiview_tests paired_tests portrait_tests predict_tests records_transfer_tests results_tests vein_learn_tests vein_tests
"$py" -B muscle_test.py > /dev/null
echo "Muscle stress checks passed"
