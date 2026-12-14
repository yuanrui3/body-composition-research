# v8 · Three ways to improve same-visit estimates

**Recalibrating v7 gave the clearest improvement on portrait crops.** Mean absolute error fell from 3.670 to 3.528 percentage points. A model trained on groups of images reached 3.514. Its small advantage over recalibrated v7 was inconclusive. The higher third of measured readings was still underestimated by about four points. Keep the existing defaults and use the new models for research comparisons.

The reference was Tanita MC-980 bioelectrical impedance analysis (BIA) for 106 adults. Each person contributed a single recording. Full frames and crops are two versions of the same session. This study cannot establish accuracy on social media, accuracy against DXA or the ability to track real changes between visits.

![Changes in average error versus the v7 mean on 97 adults with portrait crops and 99 with full frames](results/comparison.svg)

## What changed on the same adults?

The main comparison holds v7's eligibility fixed. Each adult has at least two usable views. Each cell shows the mean absolute error (MAE) of one session estimate per adult, in body-fat percentage points. Smaller is better. Candidate predictions are evaluated before any extra v8 range checks to show the effect of the algorithm alone.

| Session method | Portrait crops · 97 adults, 841 views | Full frames · 99 adults, 881 views |
|---|---:|---:|
| Training mean | 5.245 | 5.388 |
| v6 mean on the same views | 3.715 | 3.539 |
| v7 mean | 3.670 | 3.543 |
| v7 with three additional BodyM features | 3.679 | 3.556 |
| v7 on the single clearest view | 3.547 | 3.613 |
| v7 weighted by quality | 3.650 | 3.528 |
| v7 weighted by quality and pose | 3.664 | 3.520 |
| Joint model without new BodyM features | 3.629 | 3.438 |
| Joint model | 3.630 | 3.448 |
| Recalibrated v6, additional control | 3.592 | 3.428 |
| **Recalibrated v7** | **3.528** | **3.464** |
| Recalibrated joint model | 3.514 | 3.465 |

Each comparison below uses the difference in absolute errors for each adult. Negative values favor the first method. The brackets show paired 95% bootstrap intervals.

| Change in MAE | Portrait crops | Full frames |
|---|---:|---:|
| Joint model minus v7 mean | −0.039 [−0.219, +0.137] | −0.095 [−0.301, +0.111] |
| Recalibrated v7 minus v7 mean | −0.142 [−0.265, −0.015] | −0.079 [−0.247, +0.096] |
| Recalibrated joint minus v7 mean | −0.156 [−0.343, +0.035] | −0.078 [−0.319, +0.156] |
| Recalibrated joint minus recalibrated v7 | −0.014 [−0.165, +0.133] | +0.001 [−0.187, +0.166] |
| Recalibrated joint minus clearest view | −0.034 [−0.315, +0.234] | −0.148 [−0.426, +0.120] |
| Recalibrated v7 minus recalibrated v6 | −0.065 [−0.216, +0.091] | +0.036 [−0.113, +0.184] |

**Numerical support.** The recalibrated v7 averages stayed in the training reference range for all 97 and 99 adults. Requiring the joint feature vector, raw estimate and corrected estimate to be in range retained 94 adults with 826 crops and 96 adults with 872 full frames. On these matched subsets the recalibrated joint and recalibrated v7 errors were 3.419 and 3.468 for crops, and 3.459 and 3.482 for full frames. Both paired intervals still included zero. The lower crop error on the smaller subset reflects a change in the people evaluated.

## 1. Does learning several anatomical measurements help?

The [BodyM experiment](bodym.md) trained a network on 4,356 distinct frontal masks from 1,603 training participants to predict waist, hip and chest circumferences divided by height. Relative to ridge on identical inputs, mean error across the three tasks fell **15.1% on test A and 8.8% on test B**. Waist improved most. BodyM provides no body-fat reference for this test.

The frozen network transferred poorly to photographic contours. On studio crops the waist-to-height MAE was 0.156, compared with 0.042 from simply using the training mean. The corresponding hip errors were 0.143 and 0.028, and chest errors were 0.122 and 0.028. Mask bands use approximate levels from standing height, while the photo pipeline uses detected shoulders and hips. Arms and clothing also affect exterior widths. The study cannot separate these causes. The CLI keeps the three outputs internal.

Adding the three features at the same v7 penalties changed single-view BIA MAE from 3.817 to 3.834 on crops and from 3.691 to 3.701 on full frames. Both paired intervals included zero. Adding these features to the joint model changed session MAE by +0.001 and +0.010. The studio measurements were used only for the transfer audit.

**Additional alignment check.** After seeing the mismatch, we matched each band's mean and standard deviation to BodyM using only the training adults in each fold. The waist ratio error on crops fell to 0.090, still well above the constant baseline. A v7 refit with the aligned features reached 3.589 on crops and 3.488 on full frames. The changes versus unadjusted v7 were −0.081 [−0.141, −0.022] and −0.055 [−0.114, −0.00006]. This exploratory adjustment needs a fresh cohort. It is separate from the saved point model.

## 2. Do joint predictions or complementary poses help?

The joint model learns from entire groups of views. It combines 19 weighted mean image features with three measures of disagreement and one measure of pose diversity. Each adult has equal total weight, split across available framings and distinct subsets. The final training fit used 650 sets from 102 adults. Sets include the full sequence of eligible views, the two clearest, a complementary pair, and the first and last eligible views. Identical sets count once. The ridge penalty was fixed at 0.30. [Pooling details](pooling.md) describe how quality and pose affect each view.

The separate [partial-view diagnostic](auxiliary.md) checks for visible, repeatable bands in otherwise rejected photos. It leaves the fitted models and their eligibility rules unchanged.

For at least three eligible views, we kept the clearest view and chose a second by either quality alone or quality plus pose difference. The second choice changed for 39 of 95 adults with crops and 29 of 97 with full frames. On crops, joint MAE went from 3.461 to 3.559, a change of +0.098 [−0.071, +0.301]. On full frames it went from 3.469 to 3.479, a change of +0.011 [−0.103, +0.129]. This comparison uses v7 eligibility before extra joint bounds. For exactly two inputs the pose density weights cancel. The model still sees spread and pose difference. All views here are near frontal.

## 3. How much bias and uncertainty remain?

The correction learns a slope and intercept separately for each framing from predictions on adults held out within the training set. It requires no personal measurement at inference. It cannot calibrate an individual or verify their body-fat percentage from agreement among photos.

On crops, recalibrated v7 helped 58 adults and hurt 39. The regression slope of measured BIA on estimated BIA moved from 1.239 to 1.055. The average signed error moved from +0.27 to +0.06. **Both tails still show substantial bias.** Groups below are thirds of measured BIA, known only after evaluation. Positive means overestimation.

| Framing and model | Low third | Middle third | High third | Absolute error ≥5 points |
|---|---:|---:|---:|---:|
| Crop · v7 | +4.08 | +0.92 | −4.30 | 27/97 |
| Crop · recalibrated v7 | +3.32 | +0.82 | −4.06 | 27/97 |
| Crop · recalibrated joint | +3.15 | +0.57 | −4.25 | 23/97 |
| Full · v7 | +3.12 | +0.09 | −5.35 | 28/99 |
| Full · recalibrated v7 | +3.30 | +0.89 | −4.26 | 27/99 |
| Full · recalibrated joint | +3.34 | +0.77 | −4.19 | 24/99 |

### Prediction intervals for studio sessions

A separate model reserved 26 of each fold's 84 or 85 training adults for interval calibration. Only 58 or 59 remained for fitting and inner tuning. Between 20 and 25 calibration adults qualified per framing and fold. The adaptive method used view count, technical quality and disagreement. The target was 90% marginal coverage. [Calibration details](uncertainty.md) describe the disjoint splits and assumptions.

| Framing | Width rule | Covered | Mean total width in points | Interval score, lower is better |
|---|---|---:|---:|---:|
| Crop | Constant | 90/93 (96.8%) | 16.18 | 18.81 |
| Crop | Adaptive | 88/93 (94.6%) | 16.00 | 19.07 |
| Full | Constant | 85/93 (91.4%) | 15.55 | 20.24 |
| Full | Adaptive | 86/93 (92.5%) | 15.74 | 21.05 |

The separate fits retained 93 of 106 adults in each framing. The interval score adds a penalty of 20 times the distance outside the interval to its total width. Adaptive minus constant scores were +0.265 [−0.195, +0.931] for crops and +0.812 [+0.091, +1.633] for full frames. There is no clear case for adaptive widths. The saved [interval fit](results/interval_fit.json) includes its own predictor and calibration split. Its radii apply only to that predictor under comparable studio conditions. The photo command does not attach these intervals to other estimates.

## Reliability and reproduction

The [evaluation plan](PROTOCOL.md) uses the same five outer participant folds as v7. All frames, crops and scales from each person stay together. We sampled 3,476 frames and reproduced the published v7 single-view and session errors and counts within numerical precision. For each training partition we refit the comparator, including penalty selection, and generated four inner folds for the corrections. The 4,000 paired bootstrap resamples condition on the fitted predictions. They omit model-selection and retraining uncertainty. Multiple comparisons and reuse of this benchmark make these results exploratory.

As additional checks we recalibrated v6, tested contour alignment and reran the main models on 20 alternate five-fold partitions. Recalibrated v7 improved on v7 in all 20 partitions in both framings. The median improvements were 0.158 and 0.097 points. Recalibrated joint beat recalibrated v7 in only 13 of 20 crop partitions and 15 of 20 full-frame partitions. These repeats reuse the same adults. See the [main results](results/experiment.json), [sensitivity results](results/sensitivity.json) and [point coefficients](results/joint_weights.json).

Run from the repository root. The first photo command checks geometry only. For research comparisons, use distinct photos of one adult from one visit with a consistent framing. Choose `crop` for the portrait study or `full` for full frames. The software checks for identical decoded images and detected multiple people. It cannot establish identity, dates or independence. The user supplies those conditions. The tool lists input positions and exclusions without saving photos or paths. Two or more supported views are required. It retains v7's geometry checks and cannot recover rejected photos.

~~~sh
sh test_v8.sh
python -B v8/compare.py first.jpg second.jpg
python -B v8/compare.py --research --same-session --framing crop first.jpg second.jpg
~~~

To repeat the experiments, follow the [reproduction guide](../REPRODUCE.md) to prepare the studio files and indexed BodyM splits. Use a fresh ignored output directory and replace the input paths with your local directories. The studio run loads the frozen BodyM coefficients after you verify the regenerated copy. The optional figure uses the locally installed Matplotlib. The training and photo commands do not need it.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P="${BODY_PYTHON:-python3}"
STUDIO=/private/path/to/studio
BODYM=/private/path/to/bodym
"$P" -B v8/bodym.py --source "$BODYM" --jobs 2 --out rerun_v8
cmp v8/results/bodym_weights.json rerun_v8/bodym_weights.json
"$P" -B v8/experiment.py "$STUDIO" --jobs 5 --out rerun_v8 --sensitivity
"$P" -B v8/chart.py --results rerun_v8
~~~
