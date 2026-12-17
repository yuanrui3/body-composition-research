# Does a side view improve body-fat estimation?

**Keep two good front frames when the choice is between two fronts and a front plus a side.** On the same 106 adults, replacing the second front with a side increased mean absolute error (MAE) from 4.28 to 4.43 body-fat percentage points. One front alone scored 4.42. Adding a side correction to the stronger v10 estimator also failed to improve average accuracy. The existing default stays unchanged.

We measured real views of adults turning in a studio. The reference was one Tanita MC-980 bioimpedance (BIA) reading per adult. These results concern that recording setup. Independent photographs, DXA and changes between visits remain untested.

![Paired mean absolute errors and intervals for the two-frame and session comparisons](results/paired.svg)

## At the same two-frame budget

The [analysis plan](PROTOCOL.md) fixes the first front within a comparison. The second input is either another distinct front or an observed near-side frame. The previous [v7 approach](../MODEL_CARD.md#model-families) estimated side features from frontal inputs. Here the side widths come directly from the second image.

| Held-out adults | One front | Side only | Two fronts | Front + side | Change vs. two fronts [95% interval] |
|---|---:|---:|---:|---:|---:|
| All 106 | 4.423 | 5.277 | 4.278 | 4.433 | +0.156 [+0.034, +0.287] |
| 51 women | 4.634 | 5.466 | 4.510 | 4.627 | +0.117 [−0.065, +0.303] |
| 55 men | 4.228 | 5.103 | 4.062 | 4.254 | +0.192 [+0.015, +0.366] |

* **Against a single front**, the paired change was +0.010 [−0.068, +0.093]. The side helped 53 adults and hurt 53. Against two fronts it helped 32 and hurt 74. We compared each person's average loss across 32 draws.
* **With refitting**, the primary interval widened to **[−0.034, +0.365]**. The result supports preferring two front frames here. It leaves room for a small side-view gain on another sample. We also changed the frame draws 50 times and separately changed the folds 50 times. Two fronts had lower average error in all 100 reruns, which reused the same adults.
* **After support checks**, both models covered 3,204 of 3,392 matched draws and at least one draw for all 106 adults. With one vote per adult the MAEs were 4.300 and 4.493. These are range checks on inputs and predictions.
* **Bias persisted.** Two fronts underestimated women by 2.24 points on average and overestimated men by 2.06. With a side these errors were −2.48 and +2.31. Recorded sex was used only to summarize errors. The intervals for separate groups cannot establish a difference between groups.

### What changed the result?

| Comparison | Adults | Front only | With side | Paired MAE change [95% interval] |
|---|---:|---:|---:|---:|
| Concatenate two fronts so both models have 12 features | 106 | 4.277 | 4.433 | +0.157 [+0.032, +0.289] |
| Use the first eligible frames in recording order | 106 | 4.175 | 4.971 | +0.796 [+0.374, +1.232] |
| Separate arms from the front torso using v6 | 98 | 3.930 | 4.037 | +0.107 [−0.037, +0.246] |
| Pool all frames by angle and include separate widths | 106 | 4.132 | 4.388 | +0.255 [−0.079, +0.586] |
| Pool all frames and use elliptical area proxies | 106 | 4.132 | 4.003 | −0.129 [−0.432, +0.165] |

The last row uses π × front width × side depth / 4 at six corresponding relative heights. The outlines include clothing and can include arms. This geometric approximation has no calibration to physical tissue area. The small apparent gain was uncertain. In a [post hoc check](results/followup.json) with only two images, this area model scored **4.72** versus **4.28** for two fronts. Even multiplying two frontal profiles gave 4.29. The encouraging result depended on pooling many frames.

## Can a profile improve the stronger front model?

We reproduced the [v10 full-frame results](../v10/README.md) for the same 96 supported adults. A separate model learned to predict the remaining error from the median side profile. The front estimator already uses hips and thighs when available. This test adds side information to the full session, with no limit of two frames.

| Supported / offered | v10 MAE | Add side | Paired change [95% interval] | Signed bias before → after |
|---|---:|---:|---:|---:|
| 96 / 106 | 3.262 | 3.400 | +0.138 [−0.002, +0.290] | −0.08 → −0.12 |
| 49 / 51 women | 3.482 | 3.592 | +0.110 [−0.123, +0.339] | −0.77 → −0.73 |
| 47 / 55 men | 3.033 | 3.200 | +0.167 [−0.004, +0.358] | +0.64 → +0.52 |

Of the 96, 35 improved, 50 worsened and 11 retained the original score because the adjustment was unsupported. On just the 85 who received a correction, MAE went from 3.295 to 3.451. For women the mean bias was slightly closer to zero while absolute error increased. Combining orientations remains experimental.

## What the 3D work contributes

[Local 3D Studio's four-view guide](https://github.com/yuanrui3/local-3d-studio/blob/main/docs/four-view-model.md) calls for four synchronized photographs of the same pose and an anchor pose. Its [real-camera comparison](https://github.com/yuanrui3/local-3d-studio/blob/main/docs/calibrated-cameras.md) needs calibration and reserves views for evaluation. Our single-camera turns have varying poses and lack that calibration. We used the held-view idea. No reconstruction, synthetic photograph or inferred depth entered the comparison.

For 105 adults, we reserved the last side frame and trained a separate model to predict its widths using the first eligible frames of each orientation. Predicting the reserved side from two fronts gave a mean width error of **2.16% of silhouette height**, compared with **2.21%** from a front plus a side, paired change +0.049 [−0.084, +0.187]. Simply copying the first side gave 2.68%. This suggests the measured profile changes during a turn. The test cannot isolate the effects of arm position, camera angle, pose, or segmentation.

Two independent checks address geometry alone.

- On [BodyM](bodym/README.md), a measured side improved girth predictions over one front on test A. Against two fronts, the difference was uncertain on A and favored two fronts on B. Neither panel supplies measured body fat.
- On the [six UniData pairs](results/field.json) the screen recognized all twelve orientations. Three pairs fell within both fitted models' input and prediction ranges. These images lack matched body-fat measurements. Only the aggregate coverage counts are included for this optional check.

## Methods and limits

- We sampled 3,476 frames at 2 Hz from 106 matched recordings of adults drawn from 120 videos. The [v11 orientation screen](../v11/walk/profile_extract.py) accepted 1,201 fronts and 754 near-sides. All 106 adults offered at least three front frames and one side. The side rule limits the projected shoulder and hip spans to 0.25 and 0.16 torso lengths. Actual yaw is unknown. We measured six height-normalized widths over 30–58% of the full silhouette height. We reproduced v11's median side MAE of 4.910.
- The original five person folds keep every view of each person together. All preprocessing for regression, support bounds and model fitting use the training folds. For the two-frame analysis, every adult supplies 32 randomly sampled sets with equal total weight. Two fronts are averaged at the feature level. The paired model takes 12 widths. Ridge uses a penalty of 0.03 times the number of rows. We average absolute errors within each adult before averaging across adults. For the v10 correction each outer training set supplies inner held-out residuals. We fit six standardized side features without an intercept, using a penalty of 0.30 per training adult.
- We use 4,000 paired resamples of adults with predictions fixed. The additional primary interval uses 1,000 resamples, refitting both regressions with all copies of an adult kept in the original fold. No multiple-comparison adjustments were made. The same cohort has informed earlier versions. Absolute errors differ by model and coverage, so compare within rows. Individual accuracy is unestablished.

## Use the local prototype

From the project root, pass distinct stills of one adult from the same visit. The default shows geometry and eligibility. Pair mode compares one front with that front plus a side. Compare mode mirrors the primary study, using both fronts for one model and the first front plus the side for the other. Both estimates must be in range. Session mode requires two or more fronts plus at least one side. The session interface withholds the paired comparison when no side correction is supported. The evaluation also reports what happens if v10 is retained in those cases.

~~~sh
python -B -m v12.run --same-session --front front.jpg --side side.jpg
python -B -m v12.run --same-session --mode compare --front a.jpg b.jpg --side profile.jpg
python -B -m v12.run --same-session --mode session --front a.jpg b.jpg --side profile.jpg
sh test_v12.sh
~~~

The optional flags `--studio --research` request both experimental percentages only under the original controlled, full-frame 16:9 studio protocol. Neither result is validated for independent field photos. The numerical models use the full development cohort only after the comparisons above. Final fitted results on training photos do not measure generalization.

## Reproduce offline

The [study](results/study.json), [weights](results/weights.json) and [paired-view code](pairs.py) contain no participant rows. Use the existing Python environment, verified movement archive and both spreadsheets as described in [the reproduction guide](../REPRODUCE.md#rebuild-the-studio-experiments). From the project root use a fresh private directory. The acquisition step extracts videos temporarily and deletes them automatically. The optional JSON retains derived measurements for reuse and must stay private. Omit the cache for a one-step main study with `python -B -m v12.study "$STUDIO"`.

~~~sh
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B v6/make_onnx.py
python -B v12/acquire12.py "$STUDIO" --jobs 4 --private-cache rerun_v12/cohort.json
python -B -m v12.study "$STUDIO" --private-cache rerun_v12/cohort.json
python -B -m v12.followup "$STUDIO" --private-cache rerun_v12/cohort.json
python -B -m v12.figure
sh test_v12.sh
~~~

See [BodyM reproduction](bodym/README.md) for the additional mask experiment. Tests use synthetic data and aggregate reports. Private sample files and any run directories stay outside Git.
