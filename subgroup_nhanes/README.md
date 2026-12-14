# NHANES measurement audit for adults aged 18–59

**The size-only model's near-zero average error hides opposite errors by recorded sex.** The model overestimated males by 3.16 points and underestimated females by 2.89. Age alone changed little. Using separate fits by recorded sex reduced the error in both groups, but the remaining mean absolute error (MAE) was 0.43 points higher in females (95% interval 0.19 to 0.67) with age included.

This analysis uses measured height, weight and waist with a whole-body DXA reference. It cannot establish performance on photos, video, BIA or an individual. No demographic field was inferred from an image.

## Later-cycle test

Training covered 9,281 complete records in 2011–16. The 2017–18 test included 2,426 of 3,515 adult DXA file records in the selected age range. Eligibility required a completed exam, positive [total percent fat](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DXX_J.htm#DXDTOPF) and positive size measurements. The loader checks survey IDs for duplicates. Prior project work examined the same test cycle, so these comparisons are exploratory.

All four fits use the historical fixed ridge penalty of 0.03, training-only standardization and an unpenalized intercept. Size comprises height, weight, BMI, BMI squared, waist and waist divided by height. Age enters as a linear spline with knots at 30 and 45. Sex indicates separate fits by [recorded male or female code](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm#RIAGENDR). These codes cannot resolve gender identity, hormonal status or the mechanism behind observed differences.

| Inputs | MAE in percentage points |
|---|---:|
| Size | 4.357 |
| Size and age | 4.356 |
| Size and sex | 2.894 |
| Size, age and sex | 2.856 |

Adding age and sex to size changed paired MAE by −1.50 points (95% interval −1.63 to −1.37). Age after sex contributed −0.039 (−0.051 to −0.027). The legacy waist model yielded 2.937.

Bias means prediction minus DXA in percentage points. Positive values indicate overestimation. The final two columns use size, age and sex. The [race and Hispanic origin field](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm#RIDRETH3) combines self-reported categories for auditing only. It cannot separate race from ethnicity or identify genetic ancestry.

| Group | Retained / records | Size bias | Full bias [95% interval] | Full MAE |
|---|---:|---:|---:|---:|
| All | 2426 / 3515 | +0.02 | -0.17 [-0.40, +0.05] | 2.86 |
| Male | 1168 / 1650 | +3.16 | -0.32 [-0.59, -0.05] | 2.63 |
| Female | 1258 / 1865 | -2.89 | -0.03 [-0.32, +0.25] | 3.06 |
| 18–29 | 744 / 1044 | +0.09 | -0.05 [-0.41, +0.31] | 3.00 |
| 30–39 | 538 / 813 | -0.14 | -0.07 [-0.39, +0.26] | 2.88 |
| 40–49 | 546 / 778 | -0.11 | -0.49 [-0.89, -0.10] | 2.79 |
| 50–59 | 598 / 880 | +0.20 | -0.13 [-0.59, +0.34] | 2.71 |
| Mexican American | 390 / 545 | +0.86 | -0.35 [-0.67, -0.03] | 2.59 |
| Other Hispanic | 241 / 331 | +1.04 | +0.10 [-0.46, +0.66] | 2.79 |
| Non-Hispanic White | 745 / 1062 | -0.93 | +0.01 [-0.35, +0.37] | 2.86 |
| Non-Hispanic Black | 466 / 788 | +0.52 | +0.72 [+0.31, +1.14] | 3.03 |
| Non-Hispanic Asian | 437 / 578 | -0.05 | -1.36 [-2.13, -0.58] | 3.02 |
| Other, including multiracial | 147 / 211 | -0.44 | -0.37 [-1.00, +0.27] | 2.60 |

Compared with all remaining participants, full-model bias differed by +1.11 points [0.61, 1.61] in the non-Hispanic Black group and −1.45 [−2.24, −0.65] in the non-Hispanic Asian group. The 40–49 contrast was −0.41 [−0.79, −0.04]. These contrasts reflect differences in the sampled groups, missing data, measurement and model specification. They do not warrant race-based adjustments.

The group averages can also mask differences within categories. In the non-Hispanic Asian group, bias averaged −2.22 points for males (220) and −0.49 for females (217). The female-minus-male bias contrast was +1.73 [1.06, 2.40]. Across the four age bands, female MAE exceeded male MAE by 0.31 to 0.52 points. The JSON gives separate intervals for each comparison. These are exploratory comparisons on the same test sample.

## Where the measured difference appeared

Of 2,142 test participants with all six [DXA regional fat masses](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DXX_J.htm#DXXLLFAT) positive, 553 (259 female) fell in 65 age and size cells shared by at least two participants of each sex. We used the age bands above, BMI bins of 2.5, waist-to-height bins of 0.025 and height bins of 10 cm. Each cell contributed in proportion to the product of the two counts divided by their sum. Both groups therefore share the same cell distribution. Within-cell differences remain, including a mean height difference of −1.87 cm.

| DXA fat mass divided by total body mass, multiplied by 100 | Female minus male [95% interval] |
|---|---:|
| Legs | +6.23 [5.87, 6.58] |
| Trunk | +3.93 [3.69, 4.16] |
| Arms and head | +1.34 [1.25, 1.42] |
| Total | +11.49 [10.99, 11.98] |

The legs account for roughly 54% of this measured difference in the overlap sample. Each region uses whole-body mass as denominator. The result describes composition, without attributing the model's error to any body region. Dropping the height criterion retained 1,643 people and gave +10.58 overall and +5.57 from legs. Neither comparison identifies a biological cause or isolates visceral fat.

## Limits and reproduction

Primary summaries are unweighted. Approximate pointwise intervals use [survey strata and paired masked sampling units](https://wwwn.cdc.gov/nchs/nhanes/tutorials/varianceestimation.aspx), linearized means and t critical values, holding fits and overlap cells and weights fixed. They omit training uncertainty and multiple-comparison adjustment. Applying MEC exam weights to test cases gives full-model MAE 2.82, with bias +0.73 and −1.40 in the non-Hispanic Black and Asian groups respectively. Unequal retention remains, and these complete-case results do not support national estimates.

Use the [NHANES public-use survey](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx) for statistical research only. The [pinned CSV conversion](https://github.com/deepayan/nhanes-snapshot/tree/c92730678df1a7bebd26fd0a8b39406d82632a0a/data) supplies the exact twelve files for the offline reader. Place the four cycle suffixes G through J for each of DEMO, BMX and DXX in `samples/nhanes/`, keeping the compressed filenames such as `DEMO_G.csv.xz`. The [reader](survey.py) checks the SHA-256 digests and DXA counts before analysis. Keep the files and any row-level data private. Never attempt re-identification.

Run from the repository root with NumPy and SciPy installed. To use a different directory, pass `--source /path/to/nhanes` to the audit command.

```sh
python -B subgroup_nhanes/audit.py
python -B -m unittest subgroup_nhanes.test_audit
```

The script reads 12 local checksum-verified files in `samples/nhanes`, checks the [historical audit](group_audit.json) and writes [aggregates](results.json), including intersections by sex, paired MAE changes and group contrasts. Groups under 40 retain counts only. No participant rows are written.
