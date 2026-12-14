# Can studio silhouettes predict a walking cohort's BIA readings?

**Direct transfer failed.** Across 396 adults walking at usual speed, the studio side-view model missed by 10.67 percentage points on average. Adding the hip region increased error to 11.80. Simply predicting the studio mean gave 7.03. Only 13 of 396 walkers fell within the studio input and prediction ranges for both regressions. We kept the extrapolations in this stress test to expose the failure.

## What changed across cohorts?

Each column uses the same 396 adults at one speed. Errors are mean absolute error (MAE) in body-fat percentage points. Bias is prediction minus BIA. A positive sign means overestimation. The within-gait controls held out each walker during fitting.

| Model | Usual MAE | Usual bias | Fast MAE | Fast bias |
|---|---:|---:|---:|---:|
| Studio mean | 7.03 | −4.60 | 7.03 | −4.60 |
| Studio torso | 10.67 | +10.42 | 10.84 | +10.56 |
| Studio torso and hips | 11.80 | +11.69 | 12.08 | +11.89 |
| Within-gait training mean | 6.13 | 0.00 | 6.13 | 0.00 |
| Within-gait torso | 4.85 | 0.00 | 4.93 | +0.03 |
| Within-gait torso and hips | 4.80 | −0.01 | 4.85 | +0.01 |

* Adding hip bands increased transfer MAE by **1.13 points** at usual speed (paired 95% interval +1.06 to +1.20). Errors increased for 377 adults and decreased for 19. Within gait, adding hips changed MAE by −0.05 [−0.15, +0.06]. Within the studio, the corresponding change was +0.17 [+0.02, +0.32], from 4.74 to 4.91.
* At usual speed, average normalized walking widths were 3.6–5.3 studio standard deviations larger across the six bands. The six-band model's mean prediction rose 16.28 points while mean measured BIA rose 4.60. Only 22 walkers passed the torso fit's range checks and 13 passed both fits' checks. At fast speed these counts fell to nine and seven. We report counts only for panels under 40.
* In 382 walkers with both clothing conditions, changing to jacketed views increased usual-speed six-band transfer MAE from 11.64 to 16.47. A deliberately mismatched frontal studio fit applied to side-view walkers gave 6.52 MAE and −5.30 bias in all 396 walkers. Its lower error illustrates the importance of measurement scale, without establishing anatomical comparability across views.

## Can an offset rescue transfer?

After observing the shift, we held the studio coefficients fixed and estimated a single offset from the other four walking folds. The unlabelled version moved average walking scores to the studio mean. The labelled version used the other walkers' mean BIA instead. This exploratory check requires a target sample. The table uses six bands at usual speed.

| Method | All MAE | Women's MAE, n = 199 | Women's bias | Men's MAE, n = 197 | Men's bias |
|---|---:|---:|---:|---:|---:|
| Direct transfer | 11.80 | 7.92 | +7.70 | 15.71 | +15.71 |
| Center on unlabelled walking profiles | 6.45 | 9.03 | −8.58 | 3.85 | −0.58 |
| Fit offset with walking BIA | 5.46 | 5.77 | −4.00 | 5.14 | +4.04 |
| Fit full model with walking BIA | 4.80 | 4.97 | −3.59 | 4.63 | +3.61 |

Unlabelled centering reduced pooled error while worsening accuracy in women. Even a labelled offset left opposing errors of about four points despite near-zero overall bias. The offset model missed by 0.65 points more than a full within-gait refit [0.38, 0.92]. We would keep the studio fit out of walking inference.

## How the cohorts were compared

We trained a new silhouette regression on [Movement_NoFace studio recordings](../../REPRODUCE.md#rebuild-the-studio-experiments) and tested it unchanged on [Health&Gait](../../v9/gait.md). The target was the reported Tanita bioimpedance (BIA) body-fat percentage. Health&Gait supplies side-view walking masks without the RGB images and pose landmarks used by the v10 photo model. This tests transfer of a shared set of silhouette features. It does not validate the photo pipeline.

* **View selection.** The local v6 model segmented full studio frames at two samples per second. A near-side frame required projected shoulder and hip spans within 25% and 16% of shoulder-to-hip length. We kept upright, high-confidence poses with a height check and selected the largest foreground component. This approximates a side view. The videos provide no camera angle or annotated mask for verification.
* **Coverage.** Of 3,476 studio frames, 754 passed as near-side and 1,201 as frontal. All 106 adults supplied both orientations. Requiring at least two near-side frames retained 105 and gave 11.70 six-band transfer MAE at usual speed. The v9 walking checks reproduced 60,926 acceptable masks from 74,928 samples and 3,122 usable clips. Of 398 records, 396 met adult, metadata and BIA checks. All 396 provided both unjacketed directions at both speeds. Only the clothing check requires jacketed clips, retaining 382 at usual speed and 383 at fast speed.
* **Shared measurements.** The [v9 width function](../../v9/gait_control.py) takes the longest foreground run on 30 rows between 30% and 58% of silhouette height from the top. It divides widths by silhouette height and pools each five rows by their median. The first three bands approximate the torso and the last three the hip region. Arms, clothing and stride can change the apparent widths. Take each band's median over a studio recording or walking clip. For each speed, average both walking directions without a jacket. Each adult contributes once.
* **Separate training.** The transfer models use only studio means, standard deviations, ridge coefficients and BIA values. The within-cohort controls use five participant-disjoint folds with training-only scaling and the same ridge penalty of 0.03. No record, demographic variable or walking label enters the studio fit. We grouped errors by recorded sex after prediction. The [analysis plan](PROTOCOL.md) describes the additional controls.
* **Uncertainty.** Paired 95% intervals resample adults 4,000 times with predictions fixed. They omit refitting uncertainty, corrections for multiple comparisons and earlier use of both datasets. Speeds share people. Participants, movement, equipment, camera geometry and segmentation differ between cohorts, so a shift cannot be attributed to any one cause.

## Reproduce offline

From the project root use the existing interpreter, v6 detector, FFmpeg and bsdtar. The two workbooks and archive in the studio guide are required, plus the original Health&Gait table and silhouette ZIP under `samples/external/health`. The script checks the historical input digests and v9 gait results, uses temporary storage for extracted studio videos and saves only [aggregate results](results.json). No model or individual predictions are exported.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B v11/walk/transfer.py "$STUDIO" --jobs 2
python -B -m unittest v11.walk.test_transfer
~~~
