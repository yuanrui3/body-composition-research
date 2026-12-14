# Do hip and thigh widths help in walking silhouettes?

**For women walking at usual speed, adding hip and thigh regions to two torso frames left mean absolute error at 5.00 percentage points.** The second torso frame itself was more useful. A benefit for women at fast speed was sensitive to which frames we selected.

This separate [Health&Gait](https://zenodo.org/records/14039922) experiment uses walking silhouettes and a regression fitted within that dataset. It provides no direct test of the studio RGB estimator, ordinary photos, actual changes over time or other forms of body composition measurement. The reference is the recorded Tanita bioimpedance body-fat percentage.

## Same two frames, different regions

The primary test uses two individual silhouettes per adult, one from the temporal midpoint of each walking direction. For each model we average the features from both frames before fitting and predicting. Changes below are paired differences in mean absolute error (MAE) using unrounded estimates. Negative values favor the extra regions. Signed bias is prediction minus reference. All figures are percentage points.

| Speed and recorded group | Scored / eligible | Torso MAE | With hips and thighs | Change [95% interval] | Helped / hurt | Bias before → after |
|---|---:|---:|---:|---:|---:|---:|
| Usual · women | 197/199 | 5.002 | 5.002 | +0.0004 [−0.194, +0.195] | 96 / 101 | −3.45 → −3.31 |
| Usual · men | 185/197 | 4.889 | 4.946 | +0.056 [−0.117, +0.227] | 87 / 98 | +3.70 → +3.62 |
| Usual · all | 382/396 | 4.947 | 4.975 | +0.027 [−0.099, +0.159] | 183 / 199 | +0.01 → +0.05 |
| Fast · women | 198/199 | 5.656 | 5.240 | −0.417 [−0.764, −0.062] | 106 / 92 | −3.42 → −3.12 |
| Fast · men | 185/197 | 5.857 | 5.469 | −0.387 [−0.724, −0.038] | 110 / 75 | +3.76 → +3.48 |
| Fast · all | 383/396 | 5.753 | 5.351 | −0.402 [−0.640, −0.159] | 216 / 167 | +0.05 → +0.06 |

Did women gain more? The difference between women's and men's paired changes was −0.056 [−0.306, +0.206] at usual speed and −0.029 [−0.498, +0.457] at fast speed. Neither comparison establishes a greater benefit for women. Both speeds reused many of the same people. The remaining underestimation in women and overestimation in men nearly cancel in the overall averages.

## What changed for women?

| Paired comparison | Usual speed, MAE change [95% interval] | Fast speed, MAE change [95% interval] |
|---|---:|---:|
| Add hip region to two torso frames | −0.005 [−0.190, +0.180] | −0.321 [−0.637, −0.004] |
| Add thigh region to two torso frames | −0.002 [−0.050, +0.047] | −0.047 [−0.148, +0.064] |
| Add thighs when hips already included | +0.006 [−0.057, +0.066] | −0.095 [−0.241, +0.061] |
| Use two torso frames instead of one | −0.187 [−0.311, −0.066] | −0.102 [−0.246, +0.045] |
| Use two complete frames instead of one | −0.186 [−0.332, −0.044] | −0.199 [−0.352, −0.050] |
| Use one torso plus the other direction's lower regions versus one torso alone | −0.117 [−0.272, +0.039] | −0.345 [−0.589, −0.095] |
| Keep two torso frames and add the second lower view to the first, post hoc | +0.011 [−0.075, +0.098] | −0.119 [−0.251, +0.011] |

With usual walking, adding another frame lowered women's MAE from 5.189 to 5.002 for torso alone and from 5.188 to 5.002 for all regions. There is little indication that the gain specifically required lower-body information.

### Robustness

* **Clip medians.** Replacing each midpoint frame with the median features of all passing frames in that direction reduced women's torso-only MAE to 4.879 at usual speed and 4.976 at fast speed. Adding both regions then changed MAE by −0.047 [−0.204, +0.117] and −0.001 [−0.167, +0.168], respectively.
* **Timing, post hoc.** After seeing the midpoint and median results we repeated the two-frame comparison at the centers of eight consecutive eighths of each clip. We refitted at each time and averaged the eight changes in absolute error per person. Women's changes averaged −0.010 [−0.117, +0.097] at usual speed and −0.016 [−0.132, +0.107] at fast speed. Men's changes averaged −0.148 and −0.280. The fast-speed women-minus-men contrast was +0.265 [+0.082, +0.443], favoring men in this exploratory check. A frame can be selected for more than one time when samples fail quality checks. These are correlated comparisons.
* **Clothing.** Replacing one midpoint frame with its jacket-condition counterpart in the two-frame model raised usual-speed overall bias from +0.05 to +1.77. It partly compensated for underestimation in women and amplified overestimation in men. This sensitivity limits interpretation of the visible widths as anatomy.

### Do the new regions convey any hip-size information?

A separate post-hoc check reused the same participants, folds and features to predict **100 × measured hip circumference / measured height**. The table gives the change in women's MAE after adding both regions in those ratio units. These comparisons never supplied measured size to the body-fat model.

| Women's hip-to-height prediction | Usual speed | Fast speed |
|---|---:|---:|
| Two individual frames | −0.040 [−0.218, +0.143] | −0.441 [−0.694, −0.199] |
| Two clip medians | −0.182 [−0.385, +0.037] | −0.213 [−0.398, −0.022] |

The lower regions can carry information about size. For example, at fast speed, women's clip medians improved hip-size prediction while barely changing the body-fat error. Hip circumference combines several tissues and the walking outlines depend on pose. This diagnostic cannot identify fat distribution or validate the anatomical boundaries.

## Reproduction and limitations

The [study plan](PROTOCOL.md) identifies the main comparison, secondary controls and post-hoc checks. The [aggregate results](results.json) include signed bias, MAE, comparisons by recorded sex, interaction intervals, coverage and timing sensitivity. The [v9 input study](../../v9/gait.md) documents the source and coding. The two studies share participants.

* The retained archive contains silhouette masks without RGB data or joint landmarks. We verify both source file digests, all historical mask counts and the v9 MAEs and signed errors by recorded sex and speed against the checked-in aggregates. Among 398 records, 397 had the required metadata and 396 had eligible readings. Requiring both directions and both clothing conditions leaves the same 382 and 383 adults as in v9. Sex code 0 identifies women and 1 men in the supplied data. Neither age nor recorded sex enters the regression.
* Of 74,928 masks sampled at 24 evenly spaced positions per directional clip, 60,926 passed the v9 checks and 59,732 passed the additional requirement of all nine normalized widths between 0.02 and 0.42. All 3,122 clips retained at least three frames. We select the passing sample nearest the midpoint, taking the earlier frame on ties. Exact repeated masks cannot supply a second direction. Clip medians summarize the passing sample, up to 24 frames. All comparisons of regions within a condition share both samples and their quality filters. This estimates accuracy conditional on visible lower regions.
* Torso and hip proxies are v9's first and last three bands (respectively about 30–44% and 44–58% of silhouette height from the top). Each band uses the median of the longest foreground run over five sampled rows. The new thigh proxy takes 15 rows from 60–71%, sums the longest two foreground runs per row to exclude gaps, then takes the median for each consecutive five. All widths use silhouette height as denominator. Bands can contain adjacent regions, merged legs, arms and clothing.
* Every feature set and speed uses separately fitted, standardized ridge regression with penalty 0.03 and the original five folds. Standardization and fitting exclude the entire held-out adult in each fold. The jacket stress uses the no-jacket fit. For single-direction inputs we train on both directions and average the two held-out absolute errors for each participant. The split and one-lower-view comparisons also swap anchor and donor and then average the two absolute errors. All other repeated estimates are aggregated within person. This gives each person one vote.
* Intervals use 4,000 paired bootstrap resamples of those adults. Comparisons of changes by recorded sex resample separately within groups. Intervals condition on fitted predictions and omit uncertainty from fitting, design selection and multiplicity. These are exploratory results. No individual predictions or private mask features are saved.

Run from the repository root in the [project environment](../../README.md#quick-start). The tests use synthetic masks and aggregate results. The Health&Gait directory must contain the original `patients_measures.csv` and `silhouettes.zip` files.

~~~sh
P="${BODY_PYTHON:-python3}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
HEALTH=/private/path/to/health
"$P" -B v10/walk/walk_study.py --jobs 2 --source "$HEALTH" --out /private/path/to/walk-results.json
"$P" -B -m unittest v10.walk.test_walk
~~~
