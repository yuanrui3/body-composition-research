# v13 · Does pose-normalized 3D shape improve v10?

**We found no improvement over v10 for women.** Adding the reconstructed trunk increased mean absolute error (MAE) by 0.18 percentage points in the primary comparison. The paired 95% interval includes zero. Women's average underestimation grew from 0.77 to 0.88 points. We retained the existing default and kept v13 available for research.

![Body-fat estimation error by model and recorded sex, with the median reconstructed shape](results/comparison.svg)

## Body-fat results

We compared predictions with one Tanita MC-980 bioimpedance (BIA) reading per adult. The two methods used identical test people and the five original participant folds. All views of each person stayed in the same fold. Positive changes in MAE mean higher error. Bias is prediction minus reference. Each number below is in body-fat percentage points.

| Group | Scored / offered | v10 MAE | v13 MAE | Paired change [95% interval] | Bias before → after |
|---|---:|---:|---:|---:|---:|
| Women | 49 / 51 | 3.482 | 3.665 | +0.183 [−0.086, +0.457] | −0.770 → −0.881 |
| Men | 47 / 55 | 3.033 | 3.044 | +0.011 [−0.228, +0.260] | +0.641 → +0.754 |
| All | 96 / 106 | 3.262 | 3.361 | +0.099 [−0.082, +0.295] | −0.079 → −0.081 |

* Among the 49 women, 19 errors decreased, 23 increased and seven stayed unchanged. For the **42 women who received the shape correction**, MAE went from 3.383 to 3.597, a change of +0.214 [−0.094, +0.551]. Keeping v10 for seven women therefore does not explain the absence of a gain.
* The change for women minus the change for men was +0.172 [−0.191, +0.536]. We cannot establish that the correction affects the groups differently.
* All 106 adults yielded geometry. We used 2,787 of 3,476 sampled frames. Ten participants lacked a supported v10 estimate. Of the remaining 96, 14 fell outside a training range for the added shape features, so 82 received a correction. Their MAE rose from 3.204 to 3.320. The graphic shows the median diameters of the group. It contains no individual scan.

The 95% intervals resample adults 4,000 times with the predictions fixed. They omit refitting uncertainty and multiple-comparison adjustments. This previously studied cohort has informed model development. The data are individual studio recordings of a person turning, with no simultaneous calibrated cameras or independent DXA references.

## Did reconstruction improve shape measurements?

The [geometry checks](results/geometry.json) examine separate outcomes. A smaller outline error alone cannot demonstrate a better estimate of fat percentage.

**Reserved side frames.** We left the final accepted near-side view out of each reconstruction and predicted its projected widths using only its estimated pose. On 104 adults with at least three common sections and sufficient remaining views, MAE fell from 7.12% to 6.46% of projected torso length, paired change −0.65 [−1.11, −0.24]. The comparator groups observations into front and side bins and omits intermediate views. Both fitted surfaces were projected into the reserved pose. Using the binned depth directly scored 6.83%. The difference reflects both the extra usable angles and the normalization.

In the 49 women with a reserved view the contrast was 6.67% versus 6.44% [change −0.23, interval −0.78 to +0.32]. Direct binned depth gave 6.31%. The benefit for women was uncertain. Restricting the analysis to frames with three or more sections clear of arm interference or with a resolved edge left 36 women, with 5.87% versus 5.27%.

**Recorded girths.** All 51 women had complete profiles and measured girths. Regressions on shape features predicted the first two targets below on held-out people. The last row uses the geometric ratio directly. These dimensionless errors cannot be compared numerically to the BIA errors.

| Women, 51 adults | Frontal widths | Front/side bins | Pose-normalized 3D |
|---|---:|---:|---:|
| Waist / height | 0.0285 | 0.0253 | 0.0268 |
| Hip / height | 0.0278 | 0.0231 | 0.0258 |
| Waist / hip, without fitting | 0.0733 | 0.0545 | 0.0561 |

The 3D waist-to-hip ratio reduced error by 0.0172 [0.0018, 0.0335] compared with frontal widths. Using simple front and side bins yielded similar accuracy. The difference in waist-to-hip error between the normalized and binned fits was +0.0015 [−0.0041, +0.0071].

## How sensitive was the result to the model?

Each correction used the same v10 predictions. The number of corrections passing the training ranges differed, so we also compared corrections on their common subset in the [study results](results/study.json).

| Added information | Women's MAE, 49 | All adults' MAE, 96 |
|---|---:|---:|
| v10 alone | 3.482 | 3.262 |
| Nine frontal widths | 3.633 | 3.380 |
| v12 direct side measurements | 3.591 | 3.400 |
| Front and side bins without tilt adjustment | 3.714 | 3.422 |
| Intermediate angles rounded to the nearer axis, tilt adjusted | 3.706 | 3.544 |
| Continuous pose with raw outer edges | 3.557 | 3.334 |
| v13 continuous pose with arm handling | 3.665 | 3.361 |

On 79 adults where both corrections applied, using continuous angles lowered MAE by 0.202 [0.076, 0.324] compared with rounding each orientation to front or side. In the 40 women in this comparison the change was −0.148 [−0.302, +0.006]. These comparisons use the same views and tilt treatment. V10 alone still had the lowest average error in both full panels.

In a [post hoc check](results/followup.json), the six shape features alone scored 4.768 in women. Using all 18 diameters scored 4.858. Regressing on the v10 estimate alone gave 3.544, and combining that estimate with the six features gave 3.751. These exploratory regressions included out-of-range test predictions. None were adopted.

## What the shape represents

The input is one upright adult turning in front of a fixed camera, or a same-visit set of real full-length views. The output geometry is a **clothed torso and hip surface** between 0.40 and 1.20 shoulder-to-hip lengths below the shoulders. Limb poses guide edge selection. The head and limbs are excluded from the solid. Absolute scale, anatomy under clothing and camera calibration are unknown.

1. Use the existing local detector and person mask. Capture the four shoulder and hip landmarks in both image and model-estimated world coordinates from the same rotated crop. Align the image plane to the spine. Reject excessive tilt, disagreement between its 2D and 3D directions or a large shoulder-to-pelvis twist.
2. At nine levels take the median of central foreground widths in a 13-row band. Flag arm and hand contact. Prefer observed seams on accepted front views, reuse a v10 hip measurement for the bottom band when necessary, and give unresolved observations 18% weight. Clothing can still change the outline.
3. Remove components along the spine from the 3D shoulder and hip directions, then interpolate between them. Under weak perspective the projected width obeys `(w × t)² = F² c² + D² (1 − c²)`. Here `w` is width in projected torso lengths, `t` is projected divided by estimated 3D torso length, `c` is the projection of the section's left-right axis onto image horizontal after alignment, and `F,D` are transverse and sagittal diameters in the upright pose.
4. Solve each section by seven robust weighted least-squares iterations. Require at least three observations, a frontal and a near-side view, and enough variation in the measured directions for each section. All nine sections must pass. Connect 64 vertices per ellipse and close both ends to form a 1,152-triangle mesh. Volume integrates the product of linearly interpolated diameters. Ellipse perimeters use the complete elliptic integral.
5. Use waist and hip perimeter proxies, their ratio, the two corresponding depth-to-width ratios and relative trunk volume. Measured waist and hip sizes enter only the independent geometry checks. Age, sex and measured body size do not enter the correction.

The [analysis plan](PROTOCOL.md) fixes the women's comparison before v13 errors were examined. We reuse the original person-level folds. Inside each outer training set, predict v10 on an excluded inner fold, then regress its remaining BIA errors on standardized shape features. The update uses a ridge penalty of 0.30 per training adult and no intercept. Fewer than 40 eligible training adults, missing sections, out-of-range features and out-of-range estimates all leave the v10 score unchanged. A v10 abstention remains an abstention. We verified v10 predictions against the previous aggregate scores and repeated the v12 direct-side comparison.

## Local use

~~~sh
python -B -m v13.run --same-session turn.mp4
python -B -m v13.run --same-session front1.jpg front2.jpg oblique.jpg side.jpg
python -B -m v13.run --same-session --mesh rerun_v13/trunk.obj turn.mp4
sh test_v13.sh
~~~

Use at least two clear frontal frames and a near-side, preferably with additional intermediate angles. The program checks orientation separately for each frame. Use distinct photos from one visit. The caller confirms that all images show the same adult. The default output reports reconstruction and eligibility. Mesh export is optional, writes a new private file only, and uses relative units. Keep it outside version control.

Only for the original full-frame studio conditions, add `--studio --research` to compare experimental BIA estimates. Inspect `shape_used` and `fallback_to_v10` to see whether the shape changed the model path. Independent photographs and changes between visits have no measured validation here.

## Reproduce the study locally

Use the existing Python environment, the original archive and both workbooks in the [reproduction guide](../REPRODUCE.md#rebuild-the-studio-experiments). The one-step run keeps the intermediate observations in memory. It deletes temporary extracted videos automatically. The optional two-step path with `python -B -m v13.observations` and `python -B -m v13.study` accepts the same source followed by `--cache rerun_v13/measure.json`. That file contains private derived measurements. Delete it after checking the run.

~~~sh
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B v6/make_onnx.py
python -B -m v13.study "$STUDIO" --jobs 4
python -B -m v13.figure
sh test_v13.sh
~~~

For the optional exploratory regressions, use the two-step cache path above, then run `python -B -m v13.followup "$STUDIO" --cache rerun_v13/measure.json` before deleting the measurements.

[Paired comparisons](results/study.json) · [Geometry checks](results/geometry.json) · [Research weights](results/weights.json)
