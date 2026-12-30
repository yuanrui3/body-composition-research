# v16 · Do forearm shading and vascular patterns help?

**We found no reliable improvement over torso shape.** Across 15 adults, adding both cues reduced mean absolute error by 0.005 percentage points. The paired 95% interval ranged from a 0.479-point reduction to a 0.434-point increase. Both sensitivity checks showed higher error. The cues remain exploratory.

## Results on the same adults

The reference is Tanita MC-980 bioimpedance (BIA) body-fat percentage. All errors are in percentage points. Each row compares the same people and torso measurements across methods.

| Views evaluated | Adults | Shape only | + shading | + vessel response | + both |
|---|---:|---:|---:|---:|---:|
| All six widths | 15 | 3.581 | 3.579 | 3.728 | 3.577 |
| Original ten controls, six widths | 10 | 3.267 | 3.429 | 3.386 | 3.408 |
| Three widths at a time | 15 | 3.652 | 3.735 | 3.904 | 3.829 |

The combined model reduced error for 8 of 15 adults on the primary comparison. The three-width test averages errors over all 20 subsets within each person. It simulates missing measurements on the same frontal image. It cannot establish performance during a turn.

In a **post hoc** check, only 7 of 15 held-out stills met the pilot's fitted feature and prediction ranges. On those seven, error changed from 4.806 to 4.715 points (paired difference −0.090, 95% interval −0.479 to +0.267). A single image cannot test the additional two-frame requirement for live video.

## What the model learned

* **Shading.** The local data contain no grades of visible muscle definition. We sampled 26 strips between the elbow and wrist, aligned each to a 12 × 40 grid and removed smooth lighting variation. We trained a ridge regression using eight contrast, gradient and curvature features. In a separate check against mean left/right arm muscle mass from BIA, shading gave 1.001 kg error versus 0.991 kg for the training mean. Mass and visible definition are different targets. This experiment cannot evaluate abdominal definition.
* **Vascular patterns.** We trained a 24-feature RGB logistic classifier against four annotated arm images of two people from [HyperVein](https://doi.org/10.5281/zenodo.20544429) (Sheikh-Akbari and Iqbal, CC BY 4.0). We reduced the images and masks eightfold. Holding out one person at a time gave mean pixel AUROC 0.546 and average precision 0.153 at 0.113 positive prevalence. We refitted on all four images for the separate studio study, using the mean and 90th percentile of classifier responses. These are weak optical signals. They cannot establish vessel counts or physiological vascularity.
* **Resolution.** The extracted strips spanned 7.7–13.5 source pixels in width, with a median of 11.4. Resizing cannot recover missing detail. The foreground mask can include sleeves, shadows, tattoos and other objects in front of the arm.

## Study design

This pilot preceded recovery of the original video archive. We recovered one saved RGB still each for ten preselected studio controls and five previously selected examples. Each exactly matched a unique cached portrait and contour. We verified all 106 BIA targets against the original worksheets and excluded all 15 people from the [v15](../v15/README.md) shape fit. The other 91 supplied the shape baseline. This evaluates the regression on selected studio stills, with no independent video or DXA validation.

We fitted each correction to the difference between measured and shape-predicted fat percentage, leaving out one person at a time. Each fold fitted its own scaling and coefficients. The penalty was fixed in the [protocol](PROTOCOL.md). Intervals resample adults 4,000 times using fixed held-out errors. They omit uncertainty from retraining and cannot describe an individual's error. No social media examples or desired percentages entered training.

[Aggregate pilot results](results.json). The exact 15 selected inputs and their linkage are private. The experimental code describes the analysis. Its original selection cannot be reconstructed from this release.

See the [reproduction guide](../REPRODUCE.md#v15-through-v21) for dependencies and local training. Fitted artifacts from these studies are excluded.
