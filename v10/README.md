# v10 · Do hips and thighs improve estimates from multiple photos?

**In the main comparison for 49 women, the new model reduced average underestimation from 1.31 to 0.77 percentage points. Its improvement in individual accuracy was uncertain.** Mean absolute error (MAE) changed from 3.65 to 3.48, a difference of −0.17 with a paired 95% interval of −0.53 to +0.20. Of the 49 women, 29 improved and 20 got worse. The results do not establish a greater benefit in women or a reliable advantage from collecting more lower-body views.

We kept v10 experimental. We saved the fitted [research weights](results/weights.json) for further validation. No existing estimator changed. The new command reports which regions can contribute and withholds individual percentages. [Study plan](PROTOCOL.md) · [All studio comparisons](results/study.json) · [Walking study](walk/README.md) · [Matched camera setups and change](change/README.md)

![Paired changes in absolute error in women, with 95% intervals for studio and walking comparisons](results/women.svg)

## Accuracy at one visit

We sampled 3,476 frames from recordings of 106 adults aged 18–40 with one Tanita MC-980 bioimpedance (BIA) reading each. We treated each distinct eligible frame as a still. These are correlated views from a single studio recording, with less variation than independently collected photos. Each person contributed once to each comparison. All estimates use models trained without that adult. Recorded sex was used only for reporting.

The [v9 comparator](../v9/README.md) already includes upper-hip contours and an indirect hip estimate. We added visible lower hips and thighs on the same supported frames. The model uses any supported region and returns exactly the previous score if neither can contribute. Bias means prediction minus reference. All errors are percentage points. The intervals compare errors on the same people.

| Full frames | Scored / offered | v9 MAE | Add hips | Add thighs | Add both when available | Paired change vs v9 [95% interval] | Bias before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Women | 49 / 51 | 3.648 | 3.576 | 3.491 | 3.482 | −0.166 [−0.526, +0.203] | −1.31 → −0.77 |
| Men | 47 / 55 | 3.261 | 3.171 | 2.984 | 3.033 | −0.228 [−0.535, +0.080] | +1.33 → +0.64 |
| All | 96 / 106 | 3.458 | 3.377 | 3.243 | 3.262 | −0.196 [−0.427, +0.047] | −0.02 → −0.08 |

The female-minus-male difference in paired MAE changes was +0.06 [−0.41, +0.55]. The correction moved women's mean signed error up by 0.54 [+0.17, +0.92] and men's down by 0.69 [−1.02, −0.36 for signed change]. This reduces opposing biases while leaving considerable individual error. Thigh measurements supplied most of the apparent gain in women. Adding hips after thighs changed MAE by just −0.01 [−0.10, +0.08].

### Did extra photos themselves help?

| Comparison in women | N | Before | After | MAE change [95% interval] |
|---|---:|---:|---:|---:|
| v9 → v10, first two complete frames only | 46 | 3.80 | 3.72 | −0.08 [−0.51, +0.37] |
| v9 → v10, two highest quality anchors | 44 | 3.99 | 3.89 | −0.10 [−0.53, +0.30] |
| v9 → v10, both regions contributed from at least two frames each | 40 | 3.20 | 3.00 | −0.21 [−0.58, +0.18] |
| One → multiple lower-body views, identical multi-view torso estimate | 39 | 3.06 | 2.93 | −0.14 [−0.33, +0.05] |
| v9 → hip extension on portrait crops | 48 | 3.73 | 3.80 | +0.07 [−0.10, +0.26] |

Read across each row. The people differ between rows. The first two complete frames are selected before numerical support checks and use no later evidence. The v9 highest-quality pair can also use partial torso bands from the recording. The last full-frame comparison isolates adding lower-body views. Both regions passed for the single technically best complete donor and the pooled estimate, with at least two complete donors. The result is compatible with a small improvement or no gain.

Across all 78 adults with repeated usable evidence in both regions, MAE fell by 0.27 [0.01, 0.53 for improvement]. These adults were already easier to predict. The estimate for the full supported cohort is the more relevant comparison for general use.

### Removing indirect hip features from the baseline

We also refit a simple model from only the first four torso bands normalized by torso length and outer shoulder width. This excludes the v9 shape encoder. We held frames fixed for all region comparisons and required at least two complete frames with both lower regions. Each arm was trained separately with the same ridge penalty and adult folds. This diagnostic uses geometry eligibility without v9 numerical bounds.

| Group | Adults | Torso MAE | Torso + hips | Torso + thighs | Torso + both | Change, both vs torso [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Women | 46 | 3.71 | 3.74 | 3.32 | 3.33 | −0.38 [−0.93, +0.16] |
| Men | 43 | 2.91 | 2.87 | 2.54 | 2.54 | −0.37 [−0.73, +0.004] |
| All | 89 | 3.32 | 3.32 | 2.94 | 2.95 | −0.37 [−0.71, −0.04] |

For women, pooling all regions instead of taking the best single complete frame improved this simpler model by 0.39 points [0.04, 0.72]. When we kept the multi-view torso measurements and changed only how many lower-body views were used, the improvement was 0.17 [−0.09, +0.42]. This distinction matters for deciding whether to ask for another photo.

## How often could the model use these regions?

* In full frames, 43 of 49 supported women supplied in-range hips and 46 supplied thighs. Both contributed in 40. For men these counts were 44, 46 and 43 of 47. No lower measurement can rescue a failed v9 session.
* Cropping often removed the knees. Only 18 of 94 supported adults had any reliable thigh view and only ten of all 106 had two geometrically complete crops with both lower regions. No training fold met the minimum of 40 thigh donors for crops. The crop weights use hips only.
* In a [separate geometry check](results/coverage.json), none of the 299 ARA images passed the thigh checks. Two of six UniData front views and no side views passed all three region checks before numerical bounds. These inputs have no usable measured body-fat targets for this study. No field accuracy claim follows.

## Independent controls

**Walking silhouettes.** In [Health&Gait](walk/README.md), a separate model on two directional frames gave the same 5.00-point MAE with and without lower regions in 197 women at usual speed. An apparent 0.42-point reduction at fast speed fell to 0.02 when averaged over eight alternative timings. This exposes sensitivity to frame selection.

**Framing and change.** We reproduced [v6 calibration](../v6/results/calibration.json). At identical frame times in 70 adults, consistent framing reduced mean apparent drift from 1.40 to 1.05 points relative to switching between a crop and the full image. In 42 women it fell from 1.38 to 1.15. This tests framing within a single recording. No local data provide paired photo visits with DXA readings. The [frozen v6 runner](change/README.md) compares fixed-weight, setup-matched changes against equal-sized unmatched averages, a development-selected single matched setup, and zero change at identical coverage. There is no validated multi-photo tracking benefit.

## Measurement and validation details

1. Preserve v9 sampling, five resizes, screening and participant splits. Extend the aligned image strip at the same scale. Measure hip widths from 1.08 to 1.29 shoulder-to-hip lengths below the shoulders. The thigh region spans roughly 48–78% of the projected hip-to-knee distance, below the hip window. Require visible in-frame knees for thighs and reject crossed or very asymmetric legs.
2. Search outward from projected body landmarks for foreground exits with image contrast. Where a hand joins the outline require a visible interior seam clear of the hand. Exclude background between legs and reject cut edges. At least 45% of rows must pass, with median absolute width deviation at most 0.055 torso lengths. Require three of five scales and maximum deviation from the median at most 0.075 torso lengths. These are projected external widths with clothing. They do not measure fat directly.
3. For each region take the median width per torso length and per central torso width across supported frames. Fit a standardized ridge correction to the inner held-out v9 residual, separately for each framing. Four inner folds refit the entire baseline within each outer training set. Missing or unsupported regions add zero. The penalty is 0.30 on mean squared error with no intercept. Keep the baseline if the adjusted estimate would exceed the training reference range.
4. Reproduce original v9 counts, signed error and MAE within 1e−9 on both framings and the two best anchors. Use the original five held-out adult folds. The final weights are fit with all adults only after evaluation. Comparisons resample fixed adult-level differences 4,000 times. Intervals omit fitting uncertainty, reuse of participants across versions and multiple comparisons. Strata below 15 show counts only. Comparisons with fewer than 40 are descriptive.

The practical implication is to preserve the same setup and retain uncropped views through the knees when available. The data do not justify requiring more lower-body pictures or applying a correction to an individual's existing score.

## Reproduce the study

Use the [project environment](../README.md#quick-start) and run from the repository root. The test suite uses synthetic inputs and published aggregates. To inspect your own permitted inputs, first rebuild the detector as described in the quick start. Use the session option only for distinct photos of one consenting adult at a single visit with consistent framing. The CLI rejects exact and mirrored duplicates and withholds individual percentages. The internal `infer10.paired` function supplies unrounded scores for blinded aggregate evaluation.

~~~sh
P="${BODY_PYTHON:-python3}"
sh test_v10.sh
"$P" -B v10/infer10.py first.jpg second.jpg
"$P" -B v10/infer10.py --same-session --framing full first.jpg second.jpg
~~~

The [studio inputs](../REPRODUCE.md#rebuild-the-studio-experiments) are the original archive and two workbooks. Keep them in a private folder. Select a separate output directory to preserve the distributed fits and reports.

~~~sh
STUDIO=/private/path/to/studio
OUT=/private/path/to/new-results
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -B v10/trial10.py "$STUDIO" --jobs 4 --out "$OUT/regions"
"$P" -B v10/change/framing.py "$STUDIO" --jobs 4 --out "$OUT/framing.json"
~~~

See [walking inputs and commands](walk/README.md#reproduction-and-limitations) for Health&Gait and the [longitudinal guide](change/README.md#local-inputs-and-commands) for the independent DXA test. The framing control uses the studio data only.

The optional field coverage check requires the [ARA images](../REPRODUCE.md#additional-diagnostics) plus the six paired [UniData demos](https://github.com/UniData-Biometrics/body-measurements-image-dataset) under `samples/external/unidata/<directory>/front_img.png` and `side_img.png`. Use only permitted copies. Run `python3 -B v10/coverage10.py` to regenerate the aggregate coverage report. The optional chart command `python3 -B v10/figure.py` uses Matplotlib and the aggregate reports. Both commands update files in the checkout. Use a separate copy for reruns. Keep all photographs, manifests and individual results private.
