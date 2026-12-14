# What can a portrait show when both hips are cropped out?

**Visible upper-body area recovered some studio images. It remains too sensitive to framing for use as the default model.** On the same 70 longer portraits where both methods worked, the area fit was 0.79 percentage points worse than v7. On tightly cropped images where v7 had no input, the area fit improved on the training mean, but the amount of usable evidence varied sharply by pose and recorded sex.

[Plan and secondary analysis](PROTOCOL.md) · [Aggregate results](results.json) · [Field repeats](repeat.json) · [Studio repeats](resizing.json)

## Held-out studio results

We used one label-free, quality-selected frame per person from the original 3,476 frames of 106 adults in Movement_NoFace. The target was a single Tanita MC-980 bioimpedance (BIA) reading. We cropped pixels before running a fresh detector. In the main window, both original hip landmarks fell below the visible image for 103 of 106 people, including all 45 accepted by the area fit. We did not supply hip coordinates to either upper-body method. V7 could measure none of these 106 cropped inputs, so the comparator here is the mean of the eligible training adults for each model and fold.

| Main crop | Geometry | In range | MAE | Mean baseline MAE | Difference [paired 95% interval] | Bias |
|---|---:|---:|---:|---:|---:|---:|
| Planned connected outline | 11/106 | 8/106 | 4.08 | 4.82 | −0.74 [−1.71, +0.47] | −2.28 |
| Secondary silhouette area | 51/106 | 45/106 | 4.08 | 4.89 | −0.81 [−1.54, −0.10] | −0.45 |
| Area, women | 38/51 | 32/51 | 4.18 | 4.89 | −0.71 [−1.58, +0.18] | −1.92 |
| Area, men | 13/55 | 13/55 | 3.83 | 4.89 | −1.06 [−2.39, +0.17] | +3.17 |

All error figures are percentage points. MAE is mean absolute error. Bias is prediction minus measured BIA. Comparisons use only adults with a result, and each adult contributes once. The two 4.08 values come from different subsets. The area fit improved on the constant for 27 of 45 people. Among women, improvement remains uncertain and underestimation persists. Both methods beat their training means on all 30 additional participant splits. Area coverage ranged from 44 to 46 and median MAE was 3.84. These splits reuse people and cannot give independent confirmation.

## Where the area model fails

* **Longer portrait.** Of 106 adults, v7 accepted 76 and area accepted 84. On the 70 common cases, v7 scored 3.58 MAE versus 4.37 for area, a paired increase of 0.79 [0.10, 1.51]. Area lost six v7 cases and admitted 14 others. On those 14 it scored 4.28 versus 4.31 for the training mean, a difference of −0.03 [−1.25, +1.14]. Automatically filling every missing v7 result is unsupported.
* **Size.** A 3% reduction in the main window left 43 scorable adults. Only 33 of the original 45 remained eligible and 10 others gained eligibility. Even on the common 33, the mean absolute change was 0.89 points and the 90th percentile was 1.90. This post hoc repeat used the same trained folds and repeated every detection step.
* **Framing.** The shorter window excluded both hips in all 106 adults. Area scored 20 with MAE 4.45 versus 5.29 for the mean. Darkening and compressing the main window yielded 34 cases, MAE 4.41. A deliberately displaced crop produced zero acceptances. The first sampled frame without quality selection yielded no pose in any main crop, so our positive result depends on starting with a usable frame.
* **Different images.** In the separate ARA set, 120 of 299 images had no detected pose and another 53 failed confidence checks. A fivefold classifier trained only on area features could distinguish the 51 eligible studio crops from the 49 field outlines with AUC 0.89. Label and capture differences cannot be disentangled. Image-level splits cannot guarantee different people in ARA.

## Field coverage without reference labels

The earlier full torso procedure found complete outlines on four ARA images. The first two rows below are different algorithms, and the last two rows partition the area result. The final column requires all features to be in the studio training range at both sizes. There were no body-fat predictions on ARA.

| Field input | Images | Geometry | Geometry again at 97% | In range initially | In range both times |
|---|---:|---:|---:|---:|---:|
| Connected | 299 | 21 | 11 | 0 | 0 |
| Area | 299 | 49 | 39 | 20 | 17 |
| Area, development | 150 | 24 | 19 | 11 | 10 |
| Area, reserved | 149 | 25 | 20 | 9 | 7 |

Only 5.7% of field photos cleared the repeated range check. The reserved split had already been used for earlier diagnostics, and we saw geometry counts before adding the area variant. Neither coverage nor resize agreement establishes individual accuracy.

## How the comparison works

We align to the two shoulders and take six horizontal strips below the shoulder line, through approximately 0.78 shoulder spans. The first method follows each row from the middle to the first visible background exit. Opening a gap beside an arm can change this distance abruptly. After seeing 31 unstable main crops, we added a second approach using the sum of foreground probabilities across each row, including the arms. It requires background beyond both outer edges. Neither approach imputes missing hips. Pose, symmetry, occlusion, visible-edge and five-scale checks still apply. [Measurement code](shoulders.py)

Each model uses six widths per joint span and five ratios to the top band. Standardization, feature ranges, reference range and ridge regression (penalty 0.30) use the training people only. The main, shorter and longer windows each contribute when accepted. Every training participant has equal total weight across windows. Both models use the same original five person folds as v7. We reproduced the 1,618 v7 training views and refit its nested selection in each fold. The two full-cohort weight files are experimental and separate from the cross-validation scores. No recorded sex or other personal metadata entered fitting.

Paired intervals use 4,000 bootstrap resamples of fixed participant-level error differences. They omit refitting uncertainty, secondary design choices and repeated exposure to this cohort. Small subgroups are descriptive. Fewer than five supported people yield counts only. [Analysis code](analyze.py)

## Reproduce offline

Follow the [environment and data guide](../../REPRODUCE.md) to set STUDIO, build the detector and prepare ARA. Use a fresh, private working folder in an isolated checkout. The working directory holds frames and per-image features that must stay private. The analysis refits v7 from the original recordings, with no dependency on a prior cache. Keep the ARA input set and filenames fixed throughout. These commands replace the study's aggregate files and fitted weights in this checkout.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=rerun_upper
python -B v11/upper/prepare.py "$STUDIO" "$D/frames" --jobs 3
python -B v11/upper/measure.py "$D" studio
python -B v11/upper/measure.py "$D" external
python -B v11/upper/sensitivity.py "$D"
python -B v11/upper/analyze.py "$D" "$STUDIO" --jobs 3
python -B v11/upper/repeat.py "$D" "$STUDIO"
python -B v11/upper/resizing.py "$D" "$STUDIO"
~~~
