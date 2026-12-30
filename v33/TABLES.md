# v33 evidence tables

[Interpretation](README.md) · [Methods](METHODS.md) · [Selected aggregates](results.json)

Errors use percentage points against BIA. Lower mean absolute error is better. Bias is prediction minus reference. A positive bias means overestimation. The within-five count uses a strict absolute error below five points.

## Primary four-frame tests

Negative changes favor v33. The 95% intervals are paired bootstrap intervals. Adjusted p-values use Holm correction across these nine tests.

| Group and comparison | Change vs comparator (95% interval) | Adults improved | Raw p | Adjusted p |
|---|---:|---:|---:|---:|
| all v31 | -0.163 (-0.537 to +0.208) | 46 | 0.3943 | 1.0000 |
| all v32 | -0.205 (-0.542 to +0.127) | 51 | 0.2393 | 1.0000 |
| all gemini | -0.325 (-0.753 to +0.083) | 50 | 0.1296 | 0.9073 |
| lean women v31 | -0.045 (-0.661 to +0.611) | 5 | 0.8984 | 1.0000 |
| lean women v32 | -0.252 (-0.849 to +0.322) | 5 | 0.3984 | 1.0000 |
| lean women gemini | -0.982 (-2.058 to +0.322) | 7 | 0.1797 | 1.0000 |
| lean men v31 | -2.146 (-2.947 to -1.384) | 7 | 0.0156 | 0.1406 |
| lean men v32 | -1.377 (-2.162 to -0.661) | 6 | 0.0312 | 0.2500 |
| lean men gemini | +0.025 (-1.262 to +1.148) | 2 | 0.9375 | 1.0000 |

## All methods at 4 frames

Mean absolute error. Higher-muscle women can overlap with either of the two BIA-defined female groups.

| Method | all (93) | lean women (8) | lean men (7) | other women (41) | other men (37) | higher muscle women (24) |
|---|---:|---:|---:|---:|---:|---:|
| v31 | 3.250 | 3.975 | 5.185 | 3.647 | 2.287 | 4.194 |
| v32 | 3.292 | 4.182 | 4.416 | 3.496 | 2.661 | 4.059 |
| multi | 3.187 | 4.410 | 4.876 | 3.343 | 2.430 | 3.957 |
| gemini | 3.412 | 4.913 | 3.014 | 3.141 | 3.462 | 3.425 |
| blend | 3.098 | 4.561 | 4.283 | 3.197 | 2.449 | 3.682 |
| v32_adaptive | 3.168 | 4.613 | 3.522 | 3.230 | 2.719 | 3.630 |
| observations | 3.674 | 2.969 | 5.474 | 4.029 | 3.092 | 4.212 |
| shrink | 3.448 | 4.022 | 6.546 | 3.789 | 2.359 | 4.395 |
| visual25 | 3.088 | 4.050 | 5.026 | 3.435 | 2.130 | 3.929 |
| v33 | 3.087 | 3.930 | 3.039 | 3.313 | 2.664 | 3.477 |
| intercept | 3.221 | 4.103 | 3.824 | 3.421 | 2.695 | 3.743 |
| no_cues | 3.233 | 4.233 | 3.390 | 3.318 | 2.893 | 3.665 |
| no_direct | 3.057 | 3.940 | 3.364 | 3.339 | 2.496 | 3.674 |
| local_recalibrated | 3.280 | 4.109 | 4.297 | 3.469 | 2.700 | 4.012 |
| unweighted | 3.016 | 4.618 | 3.540 | 3.054 | 2.527 | 3.522 |
| stronger_weight | 3.179 | 3.674 | 2.935 | 3.498 | 2.764 | 3.505 |
| stronger_ridge | 3.071 | 4.220 | 3.197 | 3.210 | 2.643 | 3.526 |
| weaker_ridge | 3.147 | 3.866 | 3.095 | 3.466 | 2.648 | 3.561 |
| muscle_only | 3.169 | 4.412 | 2.921 | 3.287 | 2.816 | 3.693 |
| shape_only | 3.096 | 3.739 | 3.289 | 3.326 | 2.665 | 3.426 |
| drop_arm | 3.095 | 3.976 | 3.064 | 3.290 | 2.694 | 3.487 |
| drop_leg | 3.085 | 3.936 | 3.025 | 3.317 | 2.654 | 3.477 |
| drop_veins | 3.090 | 3.747 | 3.292 | 3.303 | 2.673 | 3.403 |
| drop_taper | 3.112 | 3.909 | 2.944 | 3.323 | 2.738 | 3.491 |
| drop_midsection | 3.125 | 4.009 | 3.081 | 3.342 | 2.700 | 3.586 |
| drop_thigh | 3.080 | 4.038 | 2.961 | 3.282 | 2.671 | 3.482 |

### Bias and absolute error

| Group | Method | Bias | Over | Within five | Total | Median absolute error | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | v31 | -0.846 | 39 | 69 | 93 | 2.461 | 4.244 |
| all | v32 | -0.915 | 36 | 68 | 93 | 2.754 | 4.242 |
| all | gemini | -0.091 | 41 | 68 | 93 | 2.900 | 4.308 |
| all | v33 | -0.771 | 35 | 76 | 93 | 2.743 | 3.823 |
| all | no_cues | -0.894 | 35 | 74 | 93 | 2.894 | 3.986 |
| lean women | v31 | +3.932 | 7 | 5 | 8 | 2.662 | 5.542 |
| lean women | v32 | +4.182 | 8 | 5 | 8 | 2.669 | 5.942 |
| lean women | gemini | +4.913 | 8 | 5 | 8 | 4.300 | 5.539 |
| lean women | v33 | +3.911 | 7 | 6 | 8 | 2.639 | 5.426 |
| lean women | no_cues | +4.233 | 8 | 6 | 8 | 3.283 | 5.535 |
| lean men | v31 | +5.185 | 7 | 3 | 7 | 5.178 | 5.524 |
| lean men | v32 | +4.416 | 7 | 4 | 7 | 4.313 | 4.891 |
| lean men | gemini | +2.900 | 6 | 5 | 7 | 2.900 | 3.889 |
| lean men | v33 | +2.679 | 5 | 6 | 7 | 3.181 | 3.891 |
| lean men | no_cues | +3.390 | 7 | 6 | 7 | 4.082 | 3.980 |
| other women | v31 | -2.686 | 10 | 30 | 41 | 3.244 | 4.495 |
| other women | v32 | -2.249 | 10 | 29 | 41 | 2.927 | 4.330 |
| other women | gemini | -0.805 | 13 | 32 | 41 | 2.900 | 3.832 |
| other women | v33 | -1.957 | 11 | 32 | 41 | 3.123 | 3.797 |
| other women | no_cues | -1.878 | 11 | 31 | 41 | 3.133 | 3.858 |
| other men | v31 | -0.982 | 15 | 31 | 37 | 1.579 | 3.237 |
| other men | v32 | -1.548 | 11 | 30 | 37 | 1.780 | 3.508 |
| other men | gemini | -0.949 | 14 | 26 | 37 | 2.800 | 4.571 |
| other men | v33 | -1.123 | 12 | 32 | 37 | 2.584 | 3.396 |
| other men | no_cues | -1.722 | 9 | 31 | 37 | 2.352 | 3.717 |
| higher muscle women | v31 | -1.521 | 8 | 17 | 24 | 3.149 | 5.405 |
| higher muscle women | v32 | -0.782 | 9 | 15 | 24 | 3.254 | 5.378 |
| higher muscle women | gemini | +1.642 | 12 | 17 | 24 | 2.700 | 4.311 |
| higher muscle women | v33 | +0.194 | 11 | 19 | 24 | 2.964 | 4.338 |
| higher muscle women | no_cues | -0.032 | 11 | 17 | 24 | 3.029 | 4.588 |

## All methods at 1 frame

Mean absolute error. Higher-muscle women can overlap with either of the two BIA-defined female groups.

| Method | all (93) | lean women (8) | lean men (7) | other women (41) | other men (37) | higher muscle women (24) |
|---|---:|---:|---:|---:|---:|---:|
| v31 | 3.433 | 3.885 | 5.876 | 3.722 | 2.552 | 4.509 |
| v32 | 3.476 | 3.986 | 5.310 | 3.727 | 2.741 | 4.606 |
| multi | 3.439 | 4.028 | 5.427 | 3.683 | 2.666 | 4.562 |
| gemini | 4.024 | 5.138 | 5.043 | 3.993 | 3.624 | 4.375 |
| blend | 3.351 | 4.305 | 5.312 | 3.436 | 2.680 | 4.078 |
| v32_adaptive | 3.369 | 4.141 | 5.256 | 3.543 | 2.651 | 4.291 |
| observations | 4.390 | 3.409 | 7.700 | 4.873 | 3.442 | 5.196 |
| shrink | 3.575 | 3.563 | 6.809 | 4.012 | 2.483 | 4.848 |
| visual25 | 3.391 | 3.846 | 5.995 | 3.786 | 2.362 | 4.565 |
| v33 | 3.550 | 3.918 | 4.416 | 3.823 | 3.004 | 4.323 |
| intercept | 3.518 | 3.692 | 4.663 | 3.770 | 2.984 | 4.233 |
| no_cues | 3.568 | 3.837 | 4.516 | 3.737 | 3.143 | 4.320 |
| no_direct | 3.562 | 3.813 | 4.238 | 3.916 | 2.987 | 4.600 |
| local_recalibrated | 3.582 | 3.669 | 4.681 | 3.916 | 2.986 | 4.695 |
| unweighted | 3.389 | 4.469 | 5.468 | 3.485 | 2.656 | 4.223 |
| stronger_weight | 3.694 | 3.691 | 3.916 | 4.057 | 3.250 | 4.461 |
| stronger_ridge | 3.438 | 4.044 | 4.784 | 3.634 | 2.834 | 4.153 |
| weaker_ridge | 3.699 | 3.932 | 4.128 | 3.975 | 3.261 | 4.606 |
| muscle_only | 3.528 | 3.911 | 4.333 | 3.752 | 3.044 | 4.412 |
| shape_only | 3.565 | 3.844 | 4.645 | 3.838 | 2.997 | 4.243 |
| drop_arm | 3.561 | 3.993 | 4.338 | 3.818 | 3.037 | 4.330 |
| drop_leg | 3.535 | 3.844 | 4.389 | 3.812 | 3.000 | 4.298 |
| drop_veins | 3.571 | 3.846 | 4.738 | 3.857 | 2.973 | 4.256 |
| drop_taper | 3.532 | 3.991 | 4.259 | 3.751 | 3.051 | 4.281 |
| drop_midsection | 3.549 | 3.937 | 4.436 | 3.818 | 2.998 | 4.355 |
| drop_thigh | 3.542 | 3.797 | 4.446 | 3.835 | 2.991 | 4.322 |

### Bias and absolute error

| Group | Method | Bias | Over | Within five | Total | Median absolute error | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | v31 | -0.708 | 42 | 69 | 93 | 2.666 | 4.402 |
| all | v32 | -0.792 | 38 | 69 | 93 | 2.908 | 4.411 |
| all | gemini | -0.570 | 39 | 60 | 93 | 3.200 | 5.036 |
| all | v33 | -1.137 | 36 | 68 | 93 | 3.024 | 4.435 |
| all | no_cues | -1.319 | 31 | 70 | 93 | 2.957 | 4.461 |
| lean women | v31 | +3.885 | 8 | 5 | 8 | 2.409 | 5.271 |
| lean women | v32 | +3.917 | 7 | 5 | 8 | 2.340 | 5.584 |
| lean women | gemini | +5.038 | 7 | 5 | 8 | 3.900 | 6.343 |
| lean women | v33 | +3.623 | 7 | 6 | 8 | 2.508 | 5.572 |
| lean women | no_cues | +3.786 | 7 | 6 | 8 | 2.822 | 5.445 |
| lean men | v31 | +5.876 | 7 | 2 | 7 | 5.130 | 6.015 |
| lean men | v32 | +5.310 | 7 | 4 | 7 | 4.358 | 5.489 |
| lean men | gemini | +5.043 | 7 | 4 | 7 | 4.900 | 6.250 |
| lean men | v33 | +4.416 | 7 | 4 | 7 | 4.216 | 4.841 |
| lean men | no_cues | +4.516 | 7 | 5 | 7 | 4.165 | 4.907 |
| other women | v31 | -2.576 | 10 | 29 | 41 | 2.710 | 4.620 |
| other women | v32 | -2.256 | 12 | 29 | 41 | 2.813 | 4.550 |
| other women | gemini | -1.305 | 15 | 27 | 41 | 3.500 | 4.699 |
| other women | v33 | -2.419 | 11 | 27 | 41 | 3.307 | 4.614 |
| other women | no_cues | -2.429 | 9 | 29 | 41 | 3.422 | 4.477 |
| other men | v31 | -0.878 | 17 | 33 | 37 | 1.623 | 3.493 |
| other men | v32 | -1.343 | 12 | 31 | 37 | 2.242 | 3.677 |
| other men | gemini | -2.030 | 10 | 24 | 37 | 2.300 | 4.816 |
| other men | v33 | -1.797 | 11 | 31 | 37 | 2.550 | 3.836 |
| other men | no_cues | -2.298 | 8 | 30 | 37 | 1.981 | 4.103 |
| higher muscle women | v31 | -1.457 | 8 | 14 | 24 | 3.063 | 5.630 |
| higher muscle women | v32 | -1.006 | 9 | 14 | 24 | 3.590 | 5.685 |
| higher muscle women | gemini | +1.225 | 14 | 14 | 24 | 3.850 | 5.219 |
| higher muscle women | v33 | -0.581 | 10 | 15 | 24 | 3.420 | 5.449 |
| higher muscle women | no_cues | -0.810 | 8 | 16 | 24 | 4.055 | 5.308 |

## All single images

| Group | Adults | v31 | v32 | multi | gemini | no_cues | no_direct | v33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 106 | 3.609 | 3.657 | 3.622 | 4.298 | 3.674 | 3.742 | 3.673 |
| lean women | 10 | 4.139 | 4.240 | 4.283 | 4.990 | 3.403 | 3.731 | 3.345 |
| lean men | 11 | 6.003 | 5.339 | 5.446 | 5.891 | 4.772 | 4.463 | 4.750 |
| other women | 41 | 3.722 | 3.727 | 3.683 | 3.993 | 3.737 | 3.916 | 3.823 |
| other men | 44 | 2.786 | 3.039 | 2.960 | 4.027 | 3.402 | 3.402 | 3.337 |
| higher muscle women | 25 | 4.500 | 4.605 | 4.563 | 4.432 | 4.173 | 4.539 | 4.151 |
| lean combined | 21 | 5.116 | 4.816 | 4.892 | 5.462 | 4.120 | 4.114 | 4.081 |

## Original 30

| Group | Adults | v31 | v32 | multi | gemini | no_cues | no_direct | v33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 30 | 3.740 | 3.662 | 3.714 | 3.500 | 3.506 | 3.394 | 3.340 |
| lean women | 8 | 3.975 | 4.182 | 4.410 | 4.913 | 4.233 | 3.940 | 3.930 |
| lean men | 7 | 5.185 | 4.416 | 4.876 | 3.014 | 3.390 | 3.364 | 3.039 |
| other women | 8 | 3.114 | 3.172 | 2.918 | 3.550 | 3.431 | 3.795 | 3.972 |
| other men | 7 | 2.741 | 2.874 | 2.666 | 2.314 | 2.879 | 2.344 | 2.243 |
| higher muscle women | 5 | 5.636 | 6.337 | 6.231 | 6.600 | 6.395 | 6.736 | 6.731 |
| lean combined | 15 | 4.540 | 4.291 | 4.628 | 4.027 | 3.840 | 3.671 | 3.514 |

## Additional 63

| Group | Adults | v31 | v32 | multi | gemini | no_cues | no_direct | v33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 63 | 3.017 | 3.116 | 2.936 | 3.370 | 3.103 | 2.897 | 2.967 |
| other women | 33 | 3.777 | 3.575 | 3.445 | 3.042 | 3.291 | 3.229 | 3.153 |
| other men | 30 | 2.182 | 2.611 | 2.375 | 3.730 | 2.896 | 2.532 | 2.762 |
| higher muscle women | 19 | 3.814 | 3.459 | 3.358 | 2.589 | 2.947 | 2.869 | 2.621 |

## Separate fit on 43 tested on 63

| Group | Adults | v31 | v32 | multi | gemini | no_cues | no_direct | v33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 63 | 3.930 | 3.922 | 3.833 | 3.370 | 4.609 | 4.251 | 4.287 |
| other women | 33 | 5.247 | 4.803 | 4.805 | 3.042 | 5.756 | 5.739 | 5.412 |
| other men | 30 | 2.482 | 2.954 | 2.763 | 3.730 | 3.347 | 2.614 | 3.049 |

## Stability checks

Each row averages five different full training and test splits. The splits contain the same adults. They cannot be treated as independent replication.

| Group | Adults | v31 | v32 | multi | gemini | v33 | no_cues | Splits improved by ratings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 93 | 3.175 | 3.180 | 3.094 | 3.412 | 3.090 | 3.196 | 5 |
| lean_men | 7 | 5.111 | 4.235 | 4.716 | 3.014 | 2.980 | 3.254 | 4 |
| lean_women | 8 | 3.964 | 4.003 | 4.196 | 4.913 | 3.923 | 4.132 | 5 |
| other | 78 | 2.921 | 3.000 | 2.836 | 3.294 | 3.015 | 3.095 | 5 |

## Reverse holdout

The 63 additional four-view adults supplied all training examples. The original 30 formed the test set.

| Group | Adults | v31 | v32 | multi | gemini | no_cues | v33 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 30 | 4.484 | 4.433 | 4.434 | 3.500 | 4.098 | 3.825 |
| lean_men | 7 | 6.583 | 6.533 | 6.531 | 3.014 | 5.363 | 5.085 |
| lean_women | 8 | 6.462 | 6.580 | 6.586 | 4.913 | 6.314 | 5.896 |
| other | 15 | 2.450 | 2.309 | 2.308 | 2.973 | 2.326 | 2.132 |

## Rating and threshold sensitivity

Each row uses the same fitted model. The shuffle count gives the number of 2,000 within-batch, within-fold reassignments that matched or beat the actual v33 mean absolute error. This is a diagnostic of dependence on image-specific ratings. Thresholds with fewer than five adults are omitted.

| Group | Adults | v33 | Adding ratings (95% interval) | Adding ratings without direct Gemini % | Shuffles as good |
|---|---:|---:|---:|---:|---:|
| all | 93 | 3.087 | -0.146 (-0.340 to +0.042) | -0.223 (-0.484 to +0.030) | 187 |
| lean_women | 8 | 3.930 | -0.302 (-0.546 to -0.060) | -0.169 (-0.530 to +0.167) | 777 |
| lean_men | 7 | 3.039 | -0.351 (-0.907 to +0.220) | -0.934 (-1.610 to -0.298) | 39 |
| other | 78 | 3.005 | -0.111 (-0.338 to +0.104) | -0.165 (-0.472 to +0.122) | 416 |
| women_below_20 | 8 | 3.930 | -0.302 (-0.546 to -0.060) | -0.169 (-0.530 to +0.167) | 777 |
| women_below_22 | 14 | 3.656 | -0.072 (-0.390 to +0.300) | +0.151 (-0.263 to +0.635) | 1485 |
| men_below_12 | 7 | 3.039 | -0.351 (-0.907 to +0.220) | -0.934 (-1.610 to -0.298) | 39 |
| men_below_14 | 14 | 2.987 | +0.060 (-0.376 to +0.519) | -0.160 (-0.806 to +0.540) | 175 |

## Agreement between one and four frames

The same first frame appears in both sets. The ratings come from separate Gemini chats.

| Rating | Adults | Exact agreement | Mean absolute change (0–3 scale) |
|---|---:|---:|---:|
| arm | 93 | 71.0% | 0.301 |
| leg | 93 | 59.1% | 0.430 |
| veins | 93 | 82.8% | 0.183 |
| taper | 93 | 60.2% | 0.419 |
| midsection | 93 | 68.8% | 0.333 |
| thigh | 93 | 58.1% | 0.430 |
