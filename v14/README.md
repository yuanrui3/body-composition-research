# v14 · Does 3D shape help when records are available?

**v14 did not establish an improvement over both baselines for women.** On the original participant split, it reduced average absolute error by 0.35 body-fat percentage points versus v10 and increased it by 0.04 points versus records alone. Both paired intervals include zero. Repeated splits suggest a small benefit from shape in women worth checking on new adults. The default estimator remains unchanged.

![Mean absolute errors and paired changes for the same adults](results/comparison.svg)

## Primary comparison

Values are mean absolute errors (MAE) in body-fat percentage points. Lower is better. All five models in the chart scored the same test adults. Changes are v14 minus the comparator, with paired 95% intervals from 4,000 adult resamples holding predictions fixed.

| Group | v10 | Records | 3D + records (v14) | v14 vs v10 | v14 vs records |
|---|---:|---:|---:|---:|---:|
| Women, 49 | 3.482 | 3.090 | 3.131 | −0.350 [−1.070, +0.358] | +0.042 [−0.277, +0.352] |
| All, 96 | 3.262 | 3.093 | 3.116 | −0.146 [−0.632, +0.369] | +0.023 [−0.208, +0.266] |
| Men, 47 | 3.033 | 3.096 | 3.099 | +0.066 [−0.629, +0.781] | +0.003 [−0.324, +0.358] |

Among women, average signed error (prediction minus BIA) moved from −0.77 points with v10 to +0.09 with v14. **Records alone already brought it to +0.06.** Adding 3D to records helped 25 women and hurt 24. The change in MAE for women minus the change for men was +0.039 [−0.430, +0.492]. The data do not resolve whether the benefit differs by sex.

**Coverage matters.** We reconstructed all 106 adults from 3,476 sampled frames. v10 supported 96. The records model passed its own range checks for 94 and v14 for 85. Only 79 passed all three checks. Among these 79, MAE was 3.235 for v10, 3.031 for records and 3.047 for v14. For the 39 women in this subset, the respective errors were 3.376, 2.974 and 3.092. This smaller group is descriptive.

## How much does the split matter?

Dropping the v10 requirement lets us compare records with and without shape in all 106 adults. On the original folds, MAE changed from 3.071 to 3.107 overall and from 3.077 to 3.072 among all 51 women. The direction for women was sensitive to the assignment. In 50 prespecified alternative fivefold splits, v14 improved on records for women in all 50. The mean reduction was 0.154 points for the 49 matched women and 0.208 for all 51.

We investigated that discrepancy in a [post hoc analysis](results/followup.json). The v6 fusion code independently reproduced the original full-cohort contrast and the 50-split result. We then used 1,000 more fivefold assignments from the project's earlier hash scheme. In each group we averaged the loss difference for each adult before calculating the mean and resampling people. A separate leave-one-out check trained on the other 105 adults for each prediction.

| Full cohort | Splits favoring v14 | Mean change vs records [95% interval] | Leave-one-out change [95% interval] |
|---|---:|---:|---:|
| Women, 51 | 997 / 1,000 | −0.227 [−0.556, +0.091] | −0.252 [−0.595, +0.076] |
| All, 106 | 965 / 1,000 | −0.116 [−0.338, +0.105] | −0.123 [−0.355, +0.110] |
| Men, 55 | 591 / 1,000 | −0.014 [−0.314, +0.295] | −0.004 [−0.320, +0.323] |

The original full-cohort split was unusually unfavorable to v14 in women. Of 1,000 additional splits, 995 gave a larger improvement. The 997 wins still reflect only 51 women. Averaged across assignments, 31 women improved and 20 worsened. The women-minus-men difference was −0.213 [−0.670, +0.222]. In a separate sensitivity check we resampled adults within the original fold and sex groups, refitting both direct models each time. The middle 95% of 1,000 changes for all 51 women ranged from −0.50 to +0.53. The apparent benefit remains uncertain across people.

## Other image inputs

On the 49 matched women, **v10 plus records** had MAE 2.902. Its paired change was −0.188 [−0.443, +0.069] versus records and −0.580 [−1.182, +0.031] versus v10. Adding 3D to that model increased MAE to 3.159, a change of +0.257 [−0.127, +0.624]. These two errors were 2.959 and 3.162 overall. With identical training rows for the four regressions (73–77 per fold), women's MAE was 3.112 for records, 3.246 for v14, 2.902 for v10 plus records and 3.159 for all inputs. The simpler v10 plus records combination merits independent testing.

For women, using only the four raw inputs gave 3.341 and adding 3D gave 3.280. Fitting separately by recorded sex gave 3.016 with the derived records terms and 3.103 with 3D added. Adding frontal widths to the established records model gave 3.176. Using the two orientation bins from v13 gave 2.994, compared with 3.131 using pose normalization. These secondary comparisons are exploratory. The intervals omit adjustment for multiple comparisons and uncertainty from model development.

## How the comparison works

The target is body fat percentage from one Tanita MC-980 bioimpedance (BIA) measurement per adult. We held out whole adults using the five original folds. All images of an adult, including crops, stayed together. The data came from 106 existing studio turns. There were 51 women and 55 men according to the supplied records. No demographic fields were inferred from images.

- **v10** uses the original full-frame image procedure, including hip and thigh measurements. We refit the frozen procedure inside each training split and verified the held-out errors against [v10](../v10/README.md).
- **Records alone** uses age, recorded sex, height and weight. We used the [v6 design](../v6/legacy5/model.py), which derives BMI and squared BMI and allows each continuous term to interact with recorded sex. We verified that the original records error, bias and support count reproduced. No measured girths, fat mass, impedance values or other composition fields enter the predictions.
- **v14** adds the six [v13](../v13/README.md) features to that identical records design. A pose model aligns views during a turn. An elliptical fit at nine heights approximates the clothed torso and hips. We use waist and hip perimeter relative to torso length, their ratio, two depth-to-width ratios and relative trunk volume. This geometry has no absolute size calibration. We reproduced the v13 reconstruction counts, median diameters and held-out errors.
- **v10 + records** and **v10 + records + 3D** use a single v10 estimate as a predictor. Within each outer training set, v10 produced this estimate by holding out a second fold. Each score therefore excludes the adult it describes and the entire outer test fold. The direct models use all training adults. An additional comparison in `stacked_same_train` restricts their training sets to those same eligible adults.

All new regressions use training-only centering and scaling, an unpenalized intercept and a fixed ridge penalty of 0.03 times training size. The primary comparison keeps every adult supported by v10. It includes numerical predictions outside the new models’ training ranges to avoid choosing an easier test set. Separate checks enforce the input and predicted reference ranges learned only from training adults. The [plan](PROTOCOL.md) specifies the decision rule.

This is a development cohort used for earlier experiments. Weight and the reference percentage came from the same body composition worksheet. A gain with records could reflect information shared with the reference device. The data cannot establish accuracy against DXA, transfer to ordinary photos, or tracking of change over time. No longitudinal visits, field photos or additional downloads were used.

## Reproduce locally

Follow the [reproduction guide](../REPRODUCE.md#rebuild-the-studio-experiments) to prepare the Python environment, rebuild the detector and set `STUDIO`. Run the commands from the project root. The study needs the two original workbooks and the original archive in the same source directory. The [aggregate evidence](results/study.json), [final fits](results/weights.json) and tests require no participant files. The final fits use all adults after evaluation and cannot be used to recreate held-out estimates by scoring the training set.

```sh
sh test_v14.sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m v13.observations "$STUDIO" --jobs 4 --cache rerun_v13/measure.json
python -B -m v14.study "$STUDIO" --cache rerun_v13/measure.json
python -B -m v14.followup "$STUDIO" --cache rerun_v13/measure.json
python -B -m v14.figure
```

The commands above share one private cache and delete temporary video extractions. Delete the cache after verification. For an in-memory run, skip the observations step and omit both cache arguments. The optional `--cache` accepts the private observations made by `v13.observations`. Keep that file, all input media and records outside Git. Only aggregate summaries and fitted parameters are saved. To redirect study outputs for a check, use `--out rerun_v14/check`. The plot reads the versioned results directory.

## Local research command

Use one real turning video or at least three distinct full frames of the same adult at the same visit. The reconstruction requires both front and side coverage. Ordinary photos give geometry checks only. An explicit studio confirmation refers to the original capture protocol, including its 960 × 540 framing. Matching the resolution alone is insufficient.

```sh
python -B -m v14.run --same-session turn.mp4
python -B -m v14.run --same-session --studio --research --record /private/path/visit.json turn.mp4
```

Supply a private JSON file for research mode. This fictional example shows the four numeric fields. Use the source coding of 0 for men and 1 for women only when recorded. Never guess missing information.

```json
{"age": 35, "female": 1, "height_cm": 167, "weight_kg": 65}
```

The command checks the fitted artifact against its digest, rejects duplicate stills and reflections, and withholds comparisons for inadequate geometry. Once a shape is available it checks the records and v14 models independently. Each score outside its own training support is withheld. A records-only estimate is never labeled v14. Keep terminal results private.
