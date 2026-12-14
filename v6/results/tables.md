# Studio evaluation

Of 120 clips, 106 had complete matched adult references. Those adults supplied 106 usable single frames and 92 usable videos. No frame or participant was counted twice within a fit.

All errors are percentage points against Tanita MC-980 BIA. MAE is mean absolute error. P90 is the 90th percentile of absolute error. Bias is prediction minus reference. The rightmost columns apply the fitted feature and output bounds inside each held-out fold.

## Standalone cross-validation

| Input | Eligible | MAE | P90 | Bias | In range | In-range MAE | In-range P90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6 selected frame | 106/106 | 3.729 | 7.275 | -0.148 | 93/106 | 3.307 | 6.622 |
| Measurements + v6 selected frame | 106/106 | 2.770 | 5.215 | -0.052 | 86/106 | 2.622 | 5.215 |
| v6 video | 92/106 | 3.805 | 6.602 | -0.162 | 85/106 | 3.644 | 6.586 |
| Measurements + v6 video | 92/106 | 2.816 | 5.136 | -0.076 | 76/106 | 2.836 | 5.105 |
| v5 clothing | 106/106 | 3.997 | 8.111 | -0.024 | 93/106 | 3.953 | 7.830 |
| Measurements + v5 clothing | 106/106 | 2.822 | 5.381 | +0.019 | 83/106 | 2.850 | 5.312 |
| v5 silhouette | 106/106 | 5.738 | 11.904 | -0.023 | 100/106 | 5.713 | 12.130 |
| Measurements + v5 silhouette | 106/106 | 3.324 | 6.263 | -0.117 | 88/106 | 3.277 | 5.910 |

## Matched comparisons

Negative change favors the candidate. Both fits use the same participants and the original five folds. Brackets give 95% paired bootstrap intervals from 4,000 resamples of fixed held-out errors. The final column restricts to people passing both models’ training-fold range checks.

| Candidate | Baseline | People | MAE | Baseline MAE | Change [95% interval] | Both in range, change |
|---|---|---:|---:|---:|---:|---:|
| v6 selected frame | Training mean | 106 | 3.729 | 5.386 | -1.657 [-2.439, -0.873] | 93, -1.795 [-2.487, -1.104] |
| v6 selected frame | v5 clothing | 106 | 3.729 | 3.997 | -0.268 [-0.756, +0.216] | 87, -0.610 [-1.046, -0.179] |
| v6 selected frame | v5 silhouette | 106 | 3.729 | 5.738 | -2.009 [-2.770, -1.262] | 89, -2.129 [-2.903, -1.412] |
| v6 video | Training mean | 92 | 3.805 | 5.452 | -1.647 [-2.536, -0.687] | 85, -1.521 [-2.308, -0.733] |
| v6 video | v5 clothing | 92 | 3.805 | 4.062 | -0.257 [-0.641, +0.165] | 77, -0.264 [-0.619, +0.097] |
| v6 video | v5 silhouette | 92 | 3.805 | 5.801 | -1.996 [-2.885, -1.056] | 81, -1.788 [-2.634, -0.976] |
| v6 video | v6 selected frame | 92 | 3.805 | 3.400 | +0.405 [+0.038, +0.804] | 79, +0.388 [-0.035, +0.834] |
| Measurements + v6 selected frame | Measurements | 106 | 2.770 | 3.071 | -0.301 [-0.665, +0.049] | 86, -0.491 [-0.811, -0.168] |
| Measurements + v6 selected frame | Measurements + v5 clothing | 106 | 2.770 | 2.822 | -0.053 [-0.366, +0.265] | 80, -0.320 [-0.607, -0.038] |
| Measurements + v6 selected frame | Measurements + v5 silhouette | 106 | 2.770 | 3.324 | -0.554 [-0.941, -0.179] | 82, -0.665 [-1.036, -0.297] |
| Measurements + v6 video | Measurements | 92 | 2.816 | 3.110 | -0.294 [-0.615, +0.058] | 76, -0.260 [-0.577, +0.063] |
| Measurements + v6 video | Measurements + v5 clothing | 92 | 2.816 | 2.914 | -0.098 [-0.316, +0.112] | 68, -0.068 [-0.297, +0.165] |
| Measurements + v6 video | Measurements + v5 silhouette | 92 | 2.816 | 3.432 | -0.616 [-1.012, -0.230] | 73, -0.537 [-0.879, -0.197] |
| Measurements + v6 video | Measurements + v6 selected frame | 92 | 2.816 | 2.670 | +0.146 [-0.122, +0.431] | 72, +0.184 [-0.124, +0.527] |

## Arm cue comparisons

Negative change favors the candidate. Both fits use the same participants and the original five folds. Brackets give 95% paired bootstrap intervals from 4,000 resamples of fixed held-out errors. The final column restricts to people passing both models’ training-fold range checks.

| Candidate | Baseline | People | MAE | Baseline MAE | Change [95% interval] | Both in range, change |
|---|---|---:|---:|---:|---:|---:|
| v6 video + vessel | v6 video | 92 | 3.844 | 3.805 | +0.039 [-0.054, +0.149] | 83, -0.003 [-0.085, +0.085] |
| v6 video + shading | v6 video | 92 | 3.775 | 3.805 | -0.030 [-0.227, +0.182] | 84, -0.050 [-0.228, +0.123] |
| v6 video + vessel + shading | v6 video | 92 | 3.798 | 3.805 | -0.007 [-0.217, +0.228] | 83, -0.048 [-0.232, +0.129] |
| Measurements + v6 video + vessel | Measurements + v6 video | 92 | 2.788 | 2.816 | -0.027 [-0.160, +0.127] | 75, -0.061 [-0.192, +0.078] |
| Measurements + v6 video + shading | Measurements + v6 video | 92 | 2.821 | 2.816 | +0.005 [-0.076, +0.093] | 76, +0.001 [-0.063, +0.068] |
| Measurements + v6 video + vessel + shading | Measurements + v6 video | 92 | 2.799 | 2.816 | -0.017 [-0.161, +0.152] | 75, -0.046 [-0.177, +0.088] |

Shading measures optical structure on arm strips. The frozen vessel detector learned from two people. Neither cue enters the fitted inference models. Facial geometry has zero paired observations because studio faces are obscured.

## Error by recorded survey response

Only supplied survey categories are used. Errors require at least 15 observations in that group. No race or ethnicity field was available.

| Input | Reported group | Eligible | MAE | Bias [95% interval] | In range | In-range MAE |
|---|---|---:|---:|---:|---:|---:|
| v6 selected frame | men | 55/55 | 3.620 | +1.44 [+0.27, +2.63] | 51/55 | 3.313 |
| v6 selected frame | women | 51/51 | 3.846 | -1.86 [-3.10, -0.59] | 42/51 | 3.300 |
| Measurements + v6 selected frame | men | 55/55 | 2.704 | +0.07 [-0.95, +1.05] | 48/55 | 2.594 |
| Measurements + v6 selected frame | women | 51/51 | 2.841 | -0.18 [-1.13, +0.84] | 38/51 | 2.658 |
| v6 video | men | 45/55 | 3.373 | +1.22 [-0.06, +2.43] | 43/55 | 3.475 |
| v6 video | women | 47/51 | 4.219 | -1.48 [-3.03, +0.01] | 42/51 | 3.817 |
| Measurements + v6 video | men | 45/55 | 2.604 | -0.01 [-1.20, +1.08] | 40/55 | 2.689 |
| Measurements + v6 video | women | 47/51 | 3.018 | -0.14 [-1.23, +1.00] | 36/51 | 3.000 |
| v5 clothing | men | 55/55 | 3.943 | +1.89 [+0.62, +3.13] | 50/55 | 4.047 |
| v5 clothing | women | 51/51 | 4.054 | -2.08 [-3.33, -0.76] | 43/51 | 3.844 |
| Measurements + v5 clothing | men | 55/55 | 2.798 | +0.06 [-1.01, +0.99] | 46/55 | 2.829 |
| Measurements + v5 clothing | women | 51/51 | 2.849 | -0.02 [-0.97, +1.04] | 37/51 | 2.875 |
| v5 silhouette | men | 55/55 | 5.846 | +3.77 [+2.16, +5.25] | 51/55 | 5.818 |
| v5 silhouette | women | 51/51 | 5.622 | -4.11 [-5.71, -2.55] | 49/51 | 5.603 |
| Measurements + v5 silhouette | men | 55/55 | 3.442 | -0.10 [-1.33, +1.06] | 47/55 | 3.437 |
| Measurements + v5 silhouette | women | 51/51 | 3.196 | -0.14 [-1.14, +0.98] | 41/51 | 3.094 |

## Video quality checks

| Population | Clips | Frames sampled | Frames usable | Selected frames | Videos usable |
|---|---:|---:|---:|---:|---:|
| All recordings | 120 | 3938 | 1062 | 119 | 105 |
| Matched adults | 106 | 3476 | 922 | 106 | 92 |

A frame can have several rejection reasons. Counts include all recordings.

| Rejection | Frames | Clips |
|---|---:|---:|
| No confident body pose. | 700 | 0 |
| Too few shoulder-to-hip pixels. | 3 | 0 |
| Uncertain shoulders, hips or person detection. | 34 | 0 |
| Shoulders or hips are turned, foreshortened or facing away. | 1870 | 0 |
| Excessive lean, shoulder tilt or shoulder to hip twist. | 16 | 0 |
| An elbow, forearm or wrist crosses the measurement area. | 147 | 0 |
| Raised or strongly bent arms change the torso outline. | 18 | 0 |
| Uneven arm positions obscure or distort a side boundary. | 43 | 0 |
| A required elbow or wrist is poorly visible. | 87 | 0 |
| The person mask lacks continuous support through the torso. | 15 | 0 |
| Extreme clipping or low scene contrast. | 7 | 0 |
| Insufficient edge detail at the analysis scale. | 7 | 0 |
| Cannot separate both torso edges from arms or background in every band. | 248 | 0 |
| Sudden width changes, imbalance or implausible boundary positions. | 34 | 0 |
| Need at least four usable frontal views at two samples per second. | 0 | 14 |
| Too few mutually consistent torso profiles or excessive changes in scale. | 0 | 1 |

The photo model uses the highest-ranked eligible frame from each real recording. The video model uses the median of consistent frontal frames. Sampling and selection differ from v5. These are pipeline comparisons on one studio cohort. They do not isolate a causal effect of segmentation. Intervals omit model refitting and multiple-comparison adjustment.
