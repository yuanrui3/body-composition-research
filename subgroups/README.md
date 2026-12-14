# Why the average body-fat estimate hides a gap

**On 94 held-out portrait sessions, v9 underestimated women by 1.14 percentage points and overestimated men by 1.16.** The pooled bias was −0.01. Both the anatomy of fat storage and the way the reference instrument estimates fat are plausible contributors. These observations do not distinguish their effects.

The earlier [v6](../v6/results/tables.md) and [v9](../v9/README.md) tables reported errors by recorded sex. This audit tests the difference directly, adds age and sex-by-age comparisons, and evaluates optional measurements on the same people. The [NHANES analysis](../subgroup_nhanes/README.md) extends an earlier measurement study to regional DXA, age, and combinations of sex with reported race and Hispanic origin.

![Mean signed error by age and recorded sex in studio and walking models, with a separate panel for reported race and Hispanic origin in the NHANES measurement model](bias.svg)

## What the images can tell us

Signed error is the prediction minus Tanita bioelectrical impedance analysis (BIA), in percentage points. MAE is mean absolute error. Coverage uses all 106 matched studio adults and the 396 adults with valid BIA and complete required metadata among 398 walking records. Sex is the recorded survey or dataset field. Gender identity and hormonal status were unavailable.

| Input | Women scored | Men scored | Bias, women | Bias, men | Women minus men, bias [95% interval] | MAE, women / men |
|---|---:|---:|---:|---:|---:|---:|
| v9 portrait crops | 48/51 | 46/55 | −1.14 | +1.16 | −2.30 [−3.99, −0.61] | 3.73 / 3.09 |
| v9 full frames | 49/51 | 47/55 | −1.31 | +1.33 | −2.64 [−4.40, −0.89] | 3.65 / 3.26 |
| Separate silhouettes, usual speed | 197/199 | 185/197 | −3.44 | +3.62 | −7.06 [−7.94, −6.13] | 4.89 / 4.64 |
| Separate silhouettes, fast speed | 198/199 | 185/197 | −3.40 | +3.62 | −7.02 [−7.90, −6.05] | 5.07 / 4.65 |

The evidence is strongest for **error direction**. On portrait crops, the MAE difference was +0.64 [−0.52, +1.75]. The separate estimates of women's and men's bias both have intervals that include zero, while the direct contrast excludes zero. Coverage also differs. No accuracy claim covers people for whom the model withheld a score.

The portrait model captured 5.22 points of a 7.52-point difference in mean BIA. At usual walking speed the silhouette model captured only 0.31 of 7.37. Among 70 studio adults in two shared five-point prediction bands, weighting both groups to the same mix of bands still gave a −2.74 bias difference. The weighted mean prediction differed by +0.43 within those bands. These imperfect comparisons show how a similar score can have different average errors. Neither calibration nor selection was evaluated on social media.

### Age

| Cohort and age | Scored | Bias, women | Bias, men | Combined MAE |
|---|---:|---:|---:|---:|
| Portraits, 18–24 | 59/65 | −1.52 | +1.03 | 3.72 |
| Portraits, 25–40 | 35/41 | −0.61 | +1.43 | 2.91 |
| Usual walk, 19–34 | 124/131 | −2.30 | +3.66 | 4.65 |
| Usual walk, 35–49 | 120/123 | −3.61 | +3.69 | 4.80 |
| Usual walk, 50–64 | 138/142 | −4.47 | +3.54 | 4.85 |

In portraits, adjusting for age left the bias gap at −2.30 [−4.10, −0.51]. The estimated age trend controlling for recorded sex was +0.53 points per decade [−0.77, +1.83]. This small, young sample says little about aging. No participant was over 40.

In the walking cohort, the difference between women's and men's slopes was −0.65 points per decade [−1.35, +0.04] at usual speed and −0.81 [−1.53, −0.08] at fast speed. These comparisons reuse many of the same people. Cross-sectional age differences can also reflect recruitment, body size and clothing. They cannot establish changes within people as they age.

## Can information missing from images help?

We refit the original models and used predictions held out within each training fold to learn a simple linear correction. Each row below uses the same test people within a column. Only actual recorded fields were supplied. Waist and hip indicate measured circumferences divided by measured height. The correction is an experiment that leaves all released weights, camera checks and CLI behavior unchanged.

| Additional information | Portrait MAE | Full frame MAE | Usual walk MAE | Fast walk MAE |
|---|---:|---:|---:|---:|
| Original model | 3.419 | 3.459 | 4.768 | 4.866 |
| Constant offset | 3.434 | 3.479 | 4.768 | 4.865 |
| Age | 3.435 | 3.490 | 4.766 | 4.859 |
| Sex | 3.232 | 3.182 | 3.652 | 3.817 |
| Age and sex | 3.197 | 3.171 | 3.644 | 3.777 |
| Waist | 3.369 | 3.461 | 4.753 | 4.841 |
| Waist and hip | 3.258 | 3.348 | 3.873 | 3.961 |
| Age, sex and waist | 3.014 | 3.115 | 3.413 | 3.518 |
| Age, sex, waist and hip | 3.056 | 3.197 | 3.321 | 3.450 |

* Age and sex narrowed the portrait bias difference to +0.35 [−1.35, +2.07]. The MAE change was −0.22 [−0.49, +0.04]. Adding age after sex alone contributed −0.04 [−0.11, +0.04].
* Age, sex and waist helped 60 portrait participants and hurt 34. The paired MAE change was −0.40 [−0.72, −0.09]. The specific increment of waist after age and sex was less certain at −0.18 [−0.42, +0.04].
* Adding hip to waist alone changed MAE by −0.11 [−0.36, +0.14] for portraits and −0.88 [−1.12, −0.64] for usual walking. With age and sex already included, the portrait increment of hip was +0.04 [−0.10, +0.19]. Hip circumference is an imperfect proxy for tissue composition. These results do not establish that extra hip photos will help.

**Reducing a mean bias did not equalize individual accuracy.** With age, sex and waist, women's portrait MAE fell by 0.11 [−0.35, +0.56 for improvement] and men's fell by 0.71 [+0.31, +1.12]. The remaining MAEs were 3.62 and 2.38. Their difference was +1.24 [0.08, 2.36]. This is an exploratory comparison among several options. A fixed offset for an individual would be unwarranted.

## Biological and measurement explanations

1. **The outline omits some fat stores.** A [human tracer study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3142075/) of 53 premenopausal women and 28 men found that storage of a circulating fatty acid per unit fat mass favored lower-body subcutaneous tissue in women and upper-body tissue in men. [Biopsy evidence](https://pubmed.ncbi.nlm.nih.gov/20300084/) also found a larger fraction of early differentiated fat cells in women, particularly in thigh tissue. These studies concern average differences in specific samples. They do not provide a formula for body fat from a photograph.
2. **A waist outline cannot distinguish internal compartments.** In [whole-body MRI of 481 adults](https://pubmed.ncbi.nlm.nih.gov/15941883/), women averaged 1.8 kg more abdominal subcutaneous fat at a given waist circumference. The association with visceral fat depended on age and sex. A torso photo also loses depth and captures clothing. Additional views can reduce pose noise while leaving this ambiguity.
3. **The local DXA data support testing lower-body information.** In our [regional analysis](../subgroup_nhanes/README.md#where-the-measured-difference-appeared), 553 of 2,142 complete regional scans shared comparable age, BMI, height and waist-to-height bands. Women's average whole-body DXA percentage was 11.49 points higher. Leg fat divided by whole-body mass accounted for 6.23 points, about 54% of that difference. This is a decomposition of a measured group difference in an overlap sample. It says nothing quantitative about the fraction of the photo error caused by unseen legs. The age and size bands leave residual differences.
4. **Age only partly describes changes in composition.** [Longitudinal SWAN data](https://insight.jci.org/articles/view/124865) showed faster fat gain and a shift to lean mass loss around the menopause transition even though weight gain did not accelerate. Neither image dataset provides the information needed to attribute its errors to that transition. A [separate NHANES DXA analysis](https://pubmed.ncbi.nlm.nih.gov/22301924/) also found substantial variation in body-fat percentage at the same BMI.
5. **The benchmark itself can carry a group effect.** The [studio protocol](https://www.nature.com/articles/s41597-026-07094-6) used a Tanita MC-980. [Tanita](https://tanita.com/education/how-tanita-bia-technology-works-the-science-behind-the-world-s-most-trusted-body-composition) lists age and gender among its prediction inputs. The exact participant settings and proprietary equation are unavailable. A calibration that uses those inputs may partly reproduce the device's equation. [Across 12 studies of BIA versus four-compartment references](https://pubmed.ncbi.nlm.nih.gov/41718193/), average differences ranged from −3.5 to +4.4 points and individual agreement varied widely. That range cannot calibrate either study device.

The likely model contribution is a tendency to predict closer to the sample mean when the available features are ambiguous. The [v6 error analysis](../v6/results/error_audit.json) documents the high and low ends moving in opposite directions. This can coexist with measurement effects and differences in anatomy. [Independent photo-app research](https://pubmed.ncbi.nlm.nih.gov/36215866/) found that repeatability coexisted with proportional bias and subgroup performance varied by application. Repeating a score across multiple photos is insufficient evidence of accuracy.

## Race and ethnicity

The studio workbooks and [Health&Gait records](https://github.com/AVAuco/healthgait/blob/main/README.md) lack either field. We did not assign categories from appearance, names or collection location. **Race and ethnicity remain untested for the camera model.** The separate NHANES measurement model has six [combined race and Hispanic origin categories](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm#RIDRETH3). This prevents estimating independent effects of race and ethnicity.

In 2,426 test records, signed error after including measured size, age and sex was +0.72 points for non-Hispanic Black participants and −1.36 for non-Hispanic Asian participants. The [complete table](../subgroup_nhanes/README.md) includes denominators, uncertainty, sex-specific contrasts and a survey-weight sensitivity check. In the latter group, error averaged −2.22 for men and −0.49 for women. One offset per group would hide substantial within-group differences.

[CT analysis from MESA](https://pubmed.ncbi.nlm.nih.gov/26448048/) found variation across reported groups in the waist-to-visceral-fat relationship, with different findings for subcutaneous fat. These broad categories can reveal performance disparities. They cannot identify individual biology or stand in for ancestry, genetics, environment or exposure, as emphasized by the [National Academies](https://www.nationalacademies.org/news/new-report-calls-for-changes-to-how-biomedical-research-uses-race-and-ethnicity). Recruitment, missing measurements, numerical support and model specification also need investigation.

## The experiment that would separate the sources of error

Use independent adults with same-visit photos, BIA and whole-body plus regional DXA. Include older adults and voluntary self-reported demographics. Compare torso-only views with standardized front and side views including hips and thighs on the same people. Freeze the estimator before opening the test labels. Compare coverage, signed errors and MAE by age and recorded group, including intersections with adequate precision.

For each group on identical visits, mean(photo − BIA) equals mean(photo − DXA) minus mean(BIA − DXA). This would show how much of the observed disagreement tracks the device relative to a second reference. DXA also has measurement limits. A four-compartment reference would strengthen this design. No present dataset joins all these observations.

## Methods and reproduction

The [image audit](audit_images.py) recreates [v9](../v9/README.md) and the [walking control](../v9/gait.md) with their original five participant-disjoint outer folds. Full frames and crops come from the same recordings. At each walking speed a separate ridge model combines a complete profile with the lower bands of the opposite direction. Each adult contributes the mean of two signed errors and the mean of two absolute errors. We verify cohort sizes and both aggregate errors against v9 within 1e−9. The frozen camera estimator was never applied to silhouettes.

For each additional-input experiment we fit ordinary least squares on BIA minus inner held-out predictions within each outer training partition, using four inner splits for the studio and five for walking. All base model fitting and calibration run again within each split. The resulting residual estimate is added to the outer prediction without changing eligibility. Both walking directions receive the same adjustment. No adjusted outputs are used for inference. The score overlap diagnostic uses five-point bands with at least three adults of each sex, weighting by the product of the two counts divided by their sum.

Intervals for means, group differences and paired MAE changes use 4,000 adult-level bootstrap draws, stratified by sex for between-sex differences. Linear age trends use heteroskedasticity-robust HC3 intervals with t critical values. Trends adjust for sex and a separate interaction model compares slopes. Groups with fewer than 15 scored participants retain counts only. All intervals are pointwise, conditional on fitted predictions, and omit training uncertainty, multiple comparisons and reuse of these cohorts. The age bands and diagnostic choices are exploratory. [Aggregate results](results.json) contain all estimates.

Use the [studio archive and workbooks](../REPRODUCE.md), [Health&amp;Gait silhouettes](../v9/gait.md) and [NHANES tables](../subgroup_nhanes/README.md#limits-and-reproduction). Set `STUDIO` to the directory holding the studio inputs. Keep the walking files under `samples/external/health/`. The figure needs Matplotlib. The two test modules only use synthetic inputs and fixed aggregate reports.

~~~sh
STUDIO=/path/to/studio
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B subgroups/audit_images.py "$STUDIO" --jobs 4
python -B subgroup_nhanes/audit.py
python -B subgroups/figure.py
python -B -m unittest subgroups.test_images subgroup_nhanes.test_audit
sh test_v9.sh
~~~
