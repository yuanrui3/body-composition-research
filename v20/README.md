# V20 · How much of the studio gain transfers?

V20 reduced mean absolute error against studio BIA by 0.94 percentage points. The separate upper-body model admitted more studio crops, but none of 299 field images met its appearance threshold. The baseline estimator remains unchanged. All findings are exploratory.

[Comparison plan](PROTOCOL.md) · [Studio results](results.json) · [Coverage and transfer](coverage.json) · [Reproduction guide](../REPRODUCE.md#v15-through-v21)

## Matched studio results

Of 106 adults, 100 had at least two matched timestamps and 98 passed every model's checks. The comparison used the same 395 eligible frames across candidates before the minimum-view check. Each of the five folds held out whole people. The target was one Tanita MC-980 BIA reading per person. Bias is prediction minus BIA. Errors are percentage points.

| Group | People | MAE v19 → v20 | Bias v19 → v20 | Below 5 points v19 → v20 | Paired 95% interval for MAE difference |
|---|---:|---:|---:|---:|---:|
| All | 98 | 3.90 → 2.96 | +0.97 → −0.06 | 71 → 79 | −1.34 to −0.54 |
| Women | 49 | 3.30 → 2.71 | −0.71 → −0.02 | 39 → 41 | −1.07 to −0.11 |
| Women below 20% BIA | 10 | 4.13 → 3.30 | +3.92 → +3.20 | 7 → 7 | −1.44 to −0.22 |
| Men | 49 | 4.51 → 3.21 | +2.66 → −0.11 | 32 → 38 | −1.89 to −0.64 |

V20 improved 68 of 98 individual errors, including 7 of 10 women below 20%. The lean subgroup retains substantial positive bias. The study cannot establish performance on contest competitors, DXA, other capture settings or real changes across visits. The 4,000 bootstrap draws resample participants with predictions fixed. They omit model selection, refitting uncertainty and repeated use of this cohort.

## What contributed?

The 4K source frames provide one aligned torso and five additional regions covering shoulders, arms, abdomen, hips and thighs. Each passes through the frozen v18 RGB backbone. The new regression gives each adult equal weight and averages their views. The ordering term uses training pairs separated by at least two BIA points. Recorded sex is used only in reports.

| Readout | All | Women | Women below 20% |
|---|---:|---:|---:|
| V19 reference | 3.903 | 3.296 | 4.129 |
| New torso regression | 3.160 | 2.934 | 3.689 |
| Torso with ordering | 3.165 | 2.928 | 3.663 |
| Regions without ordering | 3.043 | 2.845 | 3.460 |
| Regions with ordering, v20 | 2.961 | 2.707 | 3.300 |
| V20 with simulated ideal feedback | 2.997 | 2.697 | 3.225 |
| V20 with simulated noisy feedback | 3.007 | 2.691 | 3.288 |

The new torso regression accounts for 0.74 points of the gain. Adding the regions and ordering together reduced error by a further 0.20 points with an interval from −0.45 to +0.05. Correct within-fold ordering rose from 640 to 666 out of 773 eligible pairs. Only three eligible pairs compared lean women. No muscle or vascularity annotations were used.

No real ratings were available. Both vote scenarios use inner held-out predictions within the training folds. The simulated feedback slightly worsened overall error. The model fit excludes simulated votes. No ratings or review galleries are distributed.

## Partial photos and real-world testing

This additional experiment asks whether a separate single-photo model could cover views missing from the legacy portrait or lower-outline check. Three fixed windows crop the first eligible studio frame before any new detection. Each model learns from that window alone. The initial geometry column counts the legacy check before any regression. The new column counts held-out predictions after both appearance and range checks. The constant is the eligible training-fold mean on the same cases.

| Window | Legacy geometry | New score | MAE | Constant MAE |
|---|---:|---:|---:|---:|
| Upper body | 0/106 | 75/106 | 4.25 | 5.64 |
| Lower body | 0/106 | 0/106 | — | — |
| Longer portrait | 79/106 | 99/106 | 3.45 | 5.20 |

Of the 20 additional longer portraits, MAE was 3.57 versus 5.53 for the constant. Overestimation persisted in lean women. Two lower-body detections were insufficient for a model. The exploratory minimum was 12 training adults per fit.

For the nonstudio check, the same landmark pair had to be visible and stable at both the original size and 97%. Of 299 ARA images, 111 passed geometry initially, 106 after resizing and 80 with the same anchor both times. Six of six front controls and seven of seven earlier social photos passed repeated geometry. Zero of six side controls passed. Of the 80 ARA repeats, 55 retained the same anchor after dimming and JPEG compression. Separately, 55 retained it under a gray rectangle covering 12% of the image width and 27% of the height near the center. The rectangle need not overlap the same anatomy in every image.

**Zero field photos met the upper crop's studio similarity minimum of 0.880.** A five-fold source classifier using the difference of training centroids achieved AUC 1.00 on within-fold comparisons of 76 studio and 80 ARA upper-body features. This measures how easily the image sources can be distinguished. Resolution, background, pose, clothing and processing differences can all contribute. Field splits were by image, with no guarantee of distinct people. The field checks use no percentage labels and generated no field percentages. The field threshold applies to the separate crop model only.

## Competition photo replay

The illustrations come from [Hulmi et al., Figure 1A](https://doi.org/10.3389/fphys.2016.00689). On the six familiar Finnish development images, one picture per stage was insufficient for a standard multi-view estimate. Five also fell outside the torso appearance range. Across 22 matched crop changes out of 24 attempted, mean absolute movement in raw single-image outputs increased from 0.50 points with v19 to 0.92 with v20. No individual ground truth was available. Images and individual outputs remain private.

A useful next benchmark would pair ordinary phone photos and studio views of the same adults at the same measured visit. Freeze the models before scoring, match coverage and compare both error and refusal rates across setups. Current results give no reason to relax the appearance check.
