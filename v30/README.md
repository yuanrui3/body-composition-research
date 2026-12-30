# V30 · Calibration and muscle adjustment

V30 tests a bounded adjustment of the v29 prediction on unchanged evidence. The calibration gives more training weight to the ends of the BIA distribution. The muscle adjustment uses an image-based prediction of limb muscle index. Calibration alone lowered MAE for 11 men below 12% from 5.51 to 4.75 points, but all 11 were still overestimated. Overall MAE rose from 3.525 to 3.565. Facial geometry is absent from these estimates.

[Normal stopping aggregates](results.json) · [Readout](model30.py) · [Matched comparison](../v33/README.md)

Errors are percentage points against studio bioimpedance. Normal stopping uses a different input budget from the four-frame comparison. Fitted weights and individual results are excluded.
