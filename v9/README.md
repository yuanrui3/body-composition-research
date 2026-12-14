# v9 · Do partially visible torsos improve a same-visit estimate?

**The camera pipeline can use sections of an otherwise rejected image. The accuracy gain on this benchmark was negligible.** Of 94 qualifying studio portrait sessions, only 18 had supplementary evidence. The learned update reduced overall mean absolute error by 0.0004 percentage points. It did not extend the number of people eligible for a session estimate.

The v8 recalibrated joint model remains the comparator. The main v6 and v7 commands and all v8 weights are unchanged. v9 is an offline research experiment. No new number from partial views is enabled for individual display.

## Measured studio test

We sampled 3,476 frames from 106 adults with matched Tanita MC-980 bioimpedance readings. Each recording was evaluated twice, as near-frontal portrait crops and as full frames. Both representations remain in the same participant fold. All comparisons use the same people, with one vote per adult. A negative change in mean absolute error (MAE) favors adding partial information. All errors and changes are in body-fat percentage points.

| Input | Eligible adults | With extra evidence | No extra views MAE | Fixed pooling MAE | Learned update MAE | Learned minus baseline, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Portrait crops · all supported views | 94 | 18 | 3.4194 | 3.4153 | 3.4190 | −0.00040 [−0.00075, −0.00010] |
| Full frames · all supported views | 96 | 35 | 3.4590 | 3.4580 | 3.4585 | −0.00056 [−0.00147, +0.00018] |
| Portrait crops · two clearest | 93 | 18 | 3.4270 | 3.4150 | 3.4261 | −0.00096 [−0.00209, −0.00006] |
| Full frames · two clearest | 89 | 34 | 3.5485 | 3.5413 | 3.5465 | −0.00202 [−0.00496, +0.00027] |

The paired intervals resample the fixed predictions of adults 4,000 times. They omit uncertainty from fitting, design choices and reuse of these people across versions. A small interval excluding zero can still describe a change too small to matter. In the primary test the learned correction helped 12 people, hurt six and left 76 unchanged. Fixed pooling changed MAE by −0.0041 [−0.0088, −0.0005]. Neither approach justifies automatic promotion.

### How much could be recovered?

| Geometry check | Portrait crop | Full frame |
|---|---:|---:|
| Examined after initial screening | 1,351 | 1,519 |
| Incomplete portraits | 445 | 567 |
| At least two local bands before stress checks | 54 | 121 |
| Retained after all checks | 37 | 85 |
| Contributing views in supported sessions | 36 | 70 |
| Supported adults with an extra view covering bands 4–6 together | 1 | 1 |
| Adults with exactly one supported complete view | 5 | 7 |
| Of those adults, also having supplementary evidence | 0 | 3 |

A post-hoc count of all three lower bands in a single partial view shows why an individual lower-torso correction is particularly uncertain. The two columns may describe the same people.

A separate control kept only each participant's clearest v7 view. Supplementing it by fixed pooling changed portrait MAE from 3.8085 to 3.7872 (102 adults) and full-frame MAE from 3.6795 to 3.6640 (106 adults). Most of those adults had additional complete views available. This simulation cannot establish accuracy for the three naturally occurring single-view cases. No person with zero complete views had all six bands covered by a combination of partials.

### Retrospective group checks

These comparisons use recorded sex in the original workbooks, exclusively after prediction. The group labels never entered the estimator. Bias is the average estimate minus measured BIA.

| Framing and recorded group | Adults | Supplemented | v8 MAE | v9 MAE | v9 bias |
|---|---:|---:|---:|---:|---:|
| Crop · women | 48 | 6 | 3.7308 | 3.7306 | −1.14 |
| Crop · men | 46 | 12 | 3.0945 | 3.0938 | +1.16 |
| Full · women | 49 | 15 | 3.6474 | 3.6476 | −1.31 |
| Full · men | 47 | 20 | 3.2626 | 3.2613 | +1.33 |

The average across the whole sample conceals opposing errors. These exploratory results cannot establish a correction for someone outside this sample.

## How the update works

1. Apply the existing v8 quality, duplicate, pose and numerical support checks. Keep the matched v8 session with two or more complete photos. A complete photo that fails a model bound cannot re-enter as partial.
2. Reinspect local edges of incomplete portraits under the [v8 diagnostic](../v8/auxiliary.md). Keep frontal pose and visibility checks. Exclude joined seams, cut rows and projected arms. Normalize measured widths by aligned torso length. Require at least three passing scales per version across the original, 97% size, reflection and reflected resize. Reject a band if any retained width differs from the pooled median by more than 0.075 torso lengths. At least two bands from one view must survive, including training ranges.
3. Use a missingness mask. At each observed band, add the median across supplementary views as one vote against the number of complete photos. Missing bands and the remaining model inputs stay unchanged. The fixed comparator runs these updated features through the same fitted model. It keeps the baseline if the updated vector or output fails support.
4. The learned correction uses six standardized changes and no intercept. Fit ridge at 0.30 to residuals from four inner folds, equally weighting adults. Each inner v8 baseline has its own held-out calibration and penalty search. Refit the baseline on the outer training people. Evaluate on the untouched outer fold. Repeat for all five folds. With no extra evidence the update is exactly zero.

The [plan](PROTOCOL.md) documents the exploratory design. The [aggregate evidence](results/study.json) includes coverage, subgroup summaries, controls and paired differences. The [weights](results/region_weights.json) are tied to the saved v8 model by checksum. The full-data fit had 100 supported training adults including 42 contributors across both framings. Those counts differ from the held-out counts in each framing.

## Independent collections

- **Health&Gait** has measured BIA and side-view walking silhouettes. A [separate model on a different population](gait.md) showed small gains when a second view supplied lower bands. Among women, the intervals included zero. The walking study uses simulated missing bands and cannot validate the frozen photo model.
- **ARA** yielded four complete outlines and three additional partial views among 299 distinct crops, with zero extra views among the 149 held-out images. No machine-generated body-fat labels were used. No person grouping or adult status was assumed. These [geometry checks](results/field_check.json) measure neither BIA error nor session recovery.
- **Real-world RGB validation remains open.** No independently verified, permitted RGB test visits were available for scoring. The [external evaluator](external.md) can lock a label-free selection, enforce person and visit matching and compare the frozen models by test method and instrument. Source links and identifiable records stay outside Git.

## Running locally

Use the existing Python environment from the project root. The first photo command checks geometry. For the second command use distinct, similarly framed views from one verified adult visit. It lists the eligible anchors and supplementary views. Individual v9 display requires at least 40 supported adults both overall and in the supplemented panel of that framing, and a paired 95% upper error difference below zero against the training mean in both panels. Neither framing met the supplemented count. A null v9 result with `insufficient_validation` leaves the v8 research comparison visible. Frozen aggregate research evaluation remains available.

~~~sh
sh test_v9.sh
python -B v9/predict.py first.jpg second.jpg third.jpg
python -B v9/predict.py --research --same-session --framing crop first.jpg second.jpg third.jpg
~~~

Follow the [studio and ARA setup instructions](../REPRODUCE.md) and prepare the [Health&Gait inputs](gait.md). Replace the placeholders below with local input paths. The geometry check writes aggregate ARA counts to v9/results/field_check.json. Run it in a separate checkout to preserve the distributed copy.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P="${BODY_PYTHON:-python3}"
STUDIO=/private/path/to/studio
HEALTH=/private/path/to/health
"$P" -B v9/region_study.py "$STUDIO" --jobs 6 --out rerun_v9
"$P" -B v9/field_check.py
"$P" -B v9/gait_control.py --source "$HEALTH" --jobs 2 --out rerun_v9/gait_control.json
~~~
