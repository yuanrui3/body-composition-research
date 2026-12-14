# How much does a noisy waist or hip measurement cost?

**In this simulation, errors in waist measurement erased nearly all the benefit of adding waist to measured height and weight.** The model's mean absolute error (MAE) against DXA rose from 4.36 to 4.53 percentage points, close to the 4.54 obtained without waist. In a separate comparison, adding hip circumference to waist still helped on average. Results for women were sensitive to assumptions about how measurement errors vary with body shape.

We added errors from BodyM silhouette measurements to recorded NHANES measurements. No photo here has a paired DXA result. The experiment measures sensitivity to assumed errors. It cannot establish accuracy on real photos, a lower bound on that accuracy, or a calibration between bioimpedance and DXA.

[Study plan](PROTOCOL.md) · [Aggregate results](results.json) · [Analysis](study.py) · [Tests](test_noise.py)

## What happens when measured waist is replaced by a noisy value?

We trained on 9,281 NHANES adults aged 18–59 in 2011–16 and held out the 2017–18 cycle. Of 3,515 adult DXA file records, 2,426 met the [existing eligibility criteria](../../subgroup_nhanes/README.md). We scored the same 1,258 women and 1,168 men under every condition. All errors below are body-fat percentage points. A positive change means greater MAE.

| Inputs | Recorded MAE | MAE after simulated error | Paired change [95% interval] |
|---|---:|---:|---:|
| Training mean | 7.180 | — | — |
| Height and weight | 4.537 | — | — |
| Waist/height alone | 5.431 | 5.597 | +0.167 [+0.100, +0.233] |
| Height, weight and waist | 4.357 | 4.531 | +0.175 [+0.117, +0.233] |
| Same with recorded age and separate models by recorded sex | 2.856 | 3.168 | +0.312 [+0.228, +0.397] |

Adding measured waist to height and weight reduced MAE by 0.181 [0.110, 0.252]. Under test B errors, the paired difference from leaving waist out was −0.006 [−0.104, +0.091]. Averaging all available BodyM fronts per person reduced simulated MAE by only 0.026 [0.017, 0.035] relative to a random front. Just 173 of the 335 people had repeated eligible fronts. Test A errors raised the primary model's MAE by 0.115 [0.063, 0.167].

For women the primary model's MAE changed from 4.392 to 4.371, a difference of −0.021 [−0.087, +0.046]. Its mean signed error moved from −2.89 to −2.46. The test B encoder overestimated waist/height on average by 0.0096. That shift can offset an existing negative bias even as it makes estimates worse elsewhere. For men, MAE rose by 0.385 [0.270, 0.500]. When we allowed the error distribution to depend on measured waist/height, women's MAE instead rose by 0.106 [0.011, 0.202]. This sensitivity argues against a correction based on the apparent improvement in women.

## Does hip circumference still help?

Only the 2017–18 anthropometry file has hip circumference. We used a separate fivefold comparison within that cycle on 2,424 complete records, 1,257 of them women. We kept each survey stratum entirely in one fold, assigning successive strata cyclically. Each row uses paired out-of-fold predictions from regressions on waist/height alone and on both waist/height and hip/height. These fits use no demographics.

| Assumed source of errors | Waist MAE | Waist + hip MAE | Change [95% interval] | Change in women [95% interval] |
|---|---:|---:|---:|---:|
| Recorded dimensions | 5.441 | 4.198 | −1.243 [−1.363, −1.124] | −1.114 [−1.340, −0.888] |
| BodyM B, eight upper bands | 5.811 | 5.227 | −0.585 [−0.794, −0.375] | −0.067 [−0.364, +0.230] |
| BodyM B, all 24 bands, same ridge method | 5.685 | 4.470 | −1.214 [−1.356, −1.073] | −0.544 [−0.779, −0.308] |
| BodyM B, frozen v8 encoder | 5.620 | 4.471 | −1.149 [−1.288, −1.010] | −0.604 [−0.836, −0.372] |
| BodyM B, v8 averaged over available fronts | 5.592 | 4.436 | −1.157 [−1.297, −1.016] | −0.598 [−0.834, −0.362] |

The eight-band and 24-band fits differ only in the widths supplied to the BodyM ridge regression. The first eight widths cover approximately 23.5–32.5% of standing height below the top of the mask. Both conditions use the same full-mask scale and eligibility checks. Restricting measurements to the upper bands raised the waist-plus-hip simulation's MAE by 0.756 [0.575, 0.937] relative to all bands. Averaging v8 estimates across available masks saved 0.035 [0.025, 0.046]. These comparisons cannot tell how often an upper-body crop would work.

A post hoc check allowed errors to depend on measured waist/hip, using bins divided at 0.80, 0.85 and 0.90. Adding hip with v8 errors reduced MAE by 0.941 [0.812, 1.070] overall and 0.776 [0.560, 0.992] for women. The eight-band result for women shifted from a 0.067 to a 0.597 point improvement. That large swing underscores the uncertainty in extrapolating from one dataset to the other. The highest bin contained 77 of 335 BodyM subjects and 1,371 of 2,424 NHANES respondents.

## How to interpret the simulation

- **BodyM.** The [v8 procedure](../../v8/bodym.md) verified and retained 1,603 training subjects. Split B supplied 600 accepted fronts from 335 of 400 subjects. Split A supplied 1,021 fronts from 87 of 87 subjects. A and B share one supplied key and stay separate. The frozen nonlinear encoder and all-band linear fit reproduced prior waist and hip errors. Each person received equal weight across distinct eligible masks.
- **Transfer assumption.** We used only waist and hip circumference divided by measured height. The BodyM scan and NHANES exam may use different anatomical landmarks. No chest measurement appears in these NHANES files. We assumed additive errors in circumference/height could transfer, holding height and weight fixed. For every simulated mask we kept the signed waist and hip errors together. Their correlation was +0.58 for test B. We updated both waist in cm and waist/height consistently. No demographic data were inferred or linked across datasets.
- **Models.** Standardize on training data, fit ridge with an unpenalized intercept and penalty 0.03 on mean squared error, and freeze before adding noise. Height and weight include BMI and BMI squared. The main size model adds waist and waist/height. The recorded-age comparison uses linear splines with knots at 30 and 45. Prior examination of the final cycle makes all results exploratory.
- **Uncertainty.** We evaluated exact empirical expectations over the eligible error distribution. Simulations with 2,000 random assignments reproduced both primary test B averages within 0.002 points. The paired 95% intervals combine the NHANES survey cluster variance and the variance of independent BodyM person means using a first-order approximation. The multiplier uses the survey design's 15 degrees of freedom. Analyses weight respondents equally. Intervals omit model refitting, uncertainty about transferring errors, and adjustment for multiple comparisons. The Monte Carlo ranges in the JSON describe variability from random assignments alone.
- **Extrapolation.** Of 2,426 retained adults, 61 fell outside test B's observed waist/height range and 434 outside A's. In the secondary cohort 73 and 494 fell outside at least one ratio range, respectively. All remained in the analyses. The waist sensitivity used bins divided at 0.45, 0.50 and 0.55, with 56, 110, 78 and 91 test B subjects. The default simulation preserves the true underlying hip measurement even when adding errors from an upper-only encoder. It can overstate what a cropped image could reveal.

## Reproduce offline

Use the [NHANES tables](../../subgroup_nhanes/README.md#limits-and-reproduction) in `samples/nhanes/`, the [BodyM splits](../../REPRODUCE.md#refit-the-silhouette-projection) in `samples/external/bodym/` and the included v8 weights. Prepare the BodyM indices once with `python -B index_bodym.py samples/external/bodym`. Alternatively, set `--samples` to a separate directory with the same layout. The study reads those local inputs and writes aggregate results. The tests use generated arrays and the published results only.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B v11/noise/study.py --jobs 2
python -B -m unittest v11.noise.test_noise
~~~
