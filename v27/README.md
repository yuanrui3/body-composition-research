# V27 · Can partial views expand coverage?

**V27 returned results for ten more studio adults. The estimates were steadier across frames, but we found no clear gain in accuracy.** The additional cases averaged 4.77 percentage points of absolute error against the studio bioimpedance reading. For partial images, most results still depended on one view.

[Aggregate results](results.json) · [Study design](PROTOCOL.md) · [Reproduction guide](../REPRODUCE.md#v27) · [Model limits](../MODEL_CARD.md)

## Same resolution, same adults

We compared [v26 Outline](../v26/README.md) and v27 on 960 × 540 frames from the same studio recordings. We used up to four timestamps per adult that had already passed the earlier portrait check. Six people had too few complete v26 frames. Four more failed its appearance check. V27 could use a single view and passed all 106 preselected sets.

| Outcome in percentage points | Adults | V26 Outline | V27 |
|---|---:|---:|---:|
| Mean absolute error (MAE) against BIA on shared cases | 96 | 3.13 | 3.36 |
| MAE for women with measured BIA below 20% | 10 | 3.02 | 4.09 |
| Mean absolute difference between disjoint pairs | 86 | 1.34 | 1.05 |

We retained the v26 fold fits and aligned visibility masks, and recomputed its RGB features at the smaller resolution. V27 was trained at this resolution. Each model could use different observations from the offered timestamps. The original higher-resolution [v26 comparison](../RESULTS.md#same-person-consistency) includes a different set of people, even though its overall count is also 96.

For each four-frame set, we averaged the absolute differences over all three ways to split it into two pairs. The v26 pair scores are diagnostics for sets that passed the full check. Individual pairs could have failed on their own. Each v27 pair had to pass independently. All frames come from one visit.

| Paired change | Mean | Descriptive 95% interval |
|---|---:|---:|
| V27 minus v26, disjoint-pair disagreement | −0.29 | −0.46 to −0.11 |
| V27 minus v26, MAE | +0.22 | −0.14 to +0.57 |
| V27 set minus its first frame, MAE across 106 adults | −0.12 | −0.32 to +0.08 |

Changes use unrounded scores. These intervals resample adults with predictions fixed. They exclude the uncertainty of fitting and choosing the model. Subgroup results are exploratory, particularly because the initial lean-group analysis prompted a second fit.

## What did additional photos contribute?

The model fits each region separately to stable shoulder or pelvic landmarks. Clear upper torso, arm, waist, hip and thigh observations can come from different views of the same person at one visit. A frozen RGB encoder and shape features feed a ridge regression with explicit visibility indicators. The model uses neither demographic inputs nor previous visits at prediction time.

| V27 input | Supported / offered | MAE in points |
|---|---:|---:|
| First selected frame | 106 / 106 | 3.61 |
| Full set of selected frames | 106 / 106 | 3.49 |
| Upper crop | 91 / 106 | 4.16 |
| Upper and lower crops from different times | 88 / 100 | 4.21 |
| Two full frames with complementary features masked | 100 / 100 | 3.54 |

**Only two of the 100 physical crop pairs used both inputs.** Detecting the lower region after cropping was the main limitation. The masked experiment kept evidence extracted before masking. It is a more favorable test than detecting landmarks on partial pixels. The crop rows have different denominators and cannot establish a benefit from adding another photo.

Limited upper evidence produces a range alone. For aggregate error analysis we used its internal center. Upper torso plus waist or hip evidence can produce a point with a band. The pelvic-only tier failed the calibration criteria. Across full studio sets, held-out bands averaged ±7.36 points and included 89.6% of BIA values. Coverage on other populations and cameras is unknown.

## What transferred outside the studio?

We ran input checks on 299 ARA photos, excluding machine-generated labels. At the first size, bounded to 960 pixels on the long edge, 48 images offered v26 torso features and at least two clear regions. None passed its single-image appearance probe. V26 normally requires multiple views.

V27 found **94 candidates out of 299 (31.4%)** before the prediction bounds check. Of these, 51 had combined evidence and 43 had limited upper evidence. At 97% scale, 89 were candidates and 74 passed at both sizes. We calculated no body-fat estimates for these images.

A simple classifier distinguished studio from field upper-body features with an area under the ROC curve of 1.00 using RGB and 0.83 using geometry. The large source difference limits what can be inferred from additional coverage. These unlabelled images supply no accuracy test. No paired everyday-photo measurements or longitudinal DXA measurements were available.
