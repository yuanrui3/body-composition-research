# Estimating body fat from visible torso geometry

**Exploratory evaluation against bioimpedance in 106 adults**

A model trained on frontal torso measurements predicted studio bioimpedance readings more accurately than the training-set mean. Learning additional shape features from front and side silhouettes improved prediction of a side outline. Its contribution to body-fat prediction remained uncertain. On the same 97 adults with repeated supported portrait crops, averaging all views gave a mean absolute error of **3.715 percentage points with v6 portrait and 3.670 with v7**. The paired difference was −0.045 points, with a 95% interval from −0.184 to +0.095.

## Follow-up studies

The original v6–v7 results below serve as the baseline. Later studies reuse that cohort, so a new participant split does not remove prior development exposure. See the [study index](README.md#earlier-studies) for all follow-ups.

* **Bias and calibration.** The [v8 recalibration comparison](v8/README.md) improved mean absolute error (MAE) modestly. [Partial views](v9/README.md) changed very little. The [subgroup audit](subgroups/README.md) found near-zero aggregate bias in 94 portrait sessions alongside −1.14 points in women and +1.16 in men.
* **Visible lower body.** The [v10 experiment](v10/README.md) tested hips, thighs and additional views separately. In 39 women with repeated lower-body evidence, pooling these measurements instead of taking the best one changed MAE by −0.14 points [−0.33, +0.05] with torso evidence fixed. [Matching the camera setup](v10/change/README.md) reduced same-recording drift. Real changes between visits remain untested.
* **Upper-body crops.** The [planned connected-outline method](v11/upper/README.md) supported eight studio crops. A post hoc area method supported 45. On the latter group, MAE was 4.08 points versus 4.89 for the training mean. On 70 longer portraits supported by both methods, area was worse than v7 by 0.79 points [0.10, 1.51].
* **Transfer and calibration.** On 396 adults walking at usual speed, the [studio torso and hip regression](v11/walk/README.md) gave 11.80 points MAE versus 7.03 for the studio mean. Centering on unlabelled profiles reduced pooled MAE to 6.45 but increased women's MAE from 7.92 to 9.03.
* **Measurement sensitivity.** In a [simulation with 2,424 NHANES adults](v11/noise/README.md), adding hip circumference under assumed BodyM errors reduced MAE by 1.15 points overall and 0.60 in women. Averaging available views reduced MAE by another 0.035 points overall. The [DXA records](subgroup_nhanes/README.md) lack linked photographs. No BIA-to-DXA calibration was estimated.

## RGB models and transfer

The 106-person studio cohort supplies one Tanita BIA reference per adult. The comparisons below use the same people within each row. Differences are later minus earlier mean absolute error in percentage points. Intervals use 4,000 resamples of adults with held-out predictions fixed. They omit refitting uncertainty and prior decisions made on this cohort.

| Paired comparison | Adults | Earlier → later | Difference [95% interval] |
|---|---:|---:|---:|
| [v18 to v19, original framing](v19/results.json) | 98 | 3.77 → 3.90 | +0.13 [−0.06, +0.33] |
| [v19 to v20, full model](v20/results.json) | 98 | 3.90 → 2.96 | −0.94 [−1.34, −0.54] |
| [v20 to v21, full model](v21/results.json) | 96 | 2.89 → 2.83 | −0.05 [−0.24, +0.13] |
| [v20 to v21, separate upper crop model](v21/results.json) | 73 | 4.26 → 3.90 | −0.35 [−0.59, −0.10] |

Differences use unrounded predictions. Rejection matters. V21 accepted two fewer adults than v20. Before the appearance and range checks, the two full models each averaged 2.96 points of error on the same 100 eligible adults. The [subgroup results](v21/README.md#studio-accuracy-and-coverage) show persistent overestimation among lean women.

**What improved?** In [v20](v20/README.md), changing the torso regression accounted for 0.74 points of the 0.94-point reduction. The additional contribution of regional inputs and ordering was uncertain. Simulated feedback did not improve overall error. In [v21](v21/README.md), synthetic changes to the aligned input moved the full model's output by 2.41 points versus 3.83 with v20. The upper model moved by 1.48 versus 1.10. Stability and reference accuracy measure different properties.

**What transferred?** Neither upper model accepted any of 299 ARA images at both sizes. The source classifier separated studio from field features with AUC 1.00 in both versions. The accuracy of these models on everyday phone photos remains unknown. Separately, mean change over 22 paired crop perturbations of six competition illustrations fell from 0.92 to 0.70 points. Those repeated photos have no individual measured references and support only a sensitivity check.

## Paired views, 3D shape and recorded measurements

The [front and side experiment](v12/README.md) kept the number of frames fixed. The front-plus-side model increased absolute error by 0.156 points versus two fronts on the 106 adults. The paired interval was +0.034 to +0.287 with fixed predictions and −0.034 to +0.365 when refitting. [Pose normalization](v13/README.md) reduced projection error on withheld side frames, but adding those features as a correction to v10 showed no clear improvement in body-fat prediction.

The [v14 study](v14/README.md) used the same records design with and without six reconstructed shape descriptors. The prespecified comparison included every woman supported by v10. On these 49 women, v14 changed absolute error by −0.350 points versus v10 [−1.070, +0.358] and by +0.042 versus records [−0.277, +0.352]. Only 39 women passed all three models’ range checks. The corresponding errors were 3.38 for v10, 2.97 for records and 3.09 for v14.

In the [exploratory split check](v14/results/followup.json) covering all 51 women, v14 improved on records in 997 of 1,000 alternative partitions. Averaging loss differences within each adult first yielded a mean change of −0.227 [−0.556, +0.091]. These partitions reuse participants. No independent cohort was added and there was no change to the default estimator.

## Study design

Of 120 studio recordings, 106 had matched adult records and a Tanita MC-980 bioelectrical impedance analysis (BIA) reference. There was one usable BIA reading per person. We sampled 3,476 frames from these recordings. The original v6 geometry checks retained 922 distinct frames. The checks covered orientation, joint confidence, arm position, image quality and whether both torso boundaries could be separated from the arms and background.

We assigned adults to five folds before frame filtering. Every crop, resize and frame from one person stayed in the same fold. Training folds supplied the normalization, regression coefficients and ranges for features and predictions. The results use held-out predictions, while the final portrait and hybrid fits use all 106 adults. The studio cohort informed several rounds of method development, so an independent replication is still needed.

- **MAE** is mean absolute error against BIA. **Bias** is mean prediction minus reference. **P90** is the 90th percentile of absolute error. All three are in body-fat percentage points.
- **Eligible** means the image or recording met the measurement requirements. **Supported** additionally requires the inputs and predicted value to fall within the training fold's ranges. Comparisons use the same people and views within each row. Different rows can have different eligibility rules.
- **Intervals** use 4,000 paired bootstrap resamples of people with held-out predictions fixed. They omit refitting uncertainty and multiple-comparison adjustments. Differences use unrounded errors. Negative MAE differences favor the first model.

## How much do records and video help?

The original v6 model used six torso widths scaled by projected shoulder span. A technical quality score selected one frame without using its predicted value or reference. The video model aggregated retained width profiles by their median. Records included reported age and sex and measured height and weight.

| Studio comparison before range checks | Adults | First MAE | Second MAE | Difference [95% interval] |
|---|---:|---:|---:|---:|
| Selected frame vs training mean | 106 | 3.729 | 5.386 | −1.657 [−2.439, −0.873] |
| Selected frame vs earlier v5 clothing model | 106 | 3.729 | 3.997 | −0.268 [−0.756, +0.216] |
| Frame plus records vs selected frame | 106 | 2.770 | 3.729 | −0.96 [−1.45, −0.46] |
| Frame plus records vs records alone | 106 | 2.770 | 3.071 | −0.301 [−0.665, +0.049] |
| Video median vs selected frame | 92 | 3.805 | 3.400 | +0.405 [+0.038, +0.804] |

Adding records to a frame reduced absolute error for 68 adults and increased it for 38. The additional benefit of an image over records alone was uncertain. All 106 adults had an eligible selected frame and 92 met the video criteria, so the last row refits both models on those 92. Among the 79 supported by both, the video difference was +0.388 [−0.035, +0.834]. Video supplied several chances to obtain a good view, but pooling all retained views did not outperform technical selection here.

Adding a vessel score or an optical shading score to the video model changed MAE by +0.039 [−0.054, +0.149] and −0.030 [−0.227, +0.182], respectively. Neither entered the final predictor. Obscured faces prevented a paired evaluation of facial geometry.

## Portrait training and repeatability

In an earlier six-width experiment, 98 adults had at least two usable views. Adding a within-person agreement penalty reduced the mean absolute gap between two predictions from 2.39 to 1.57 points relative to the selected-frame fit. The change in single-view MAE was −0.06 [−0.34, +0.23]. In the highest third of measured BIA, bias worsened from −4.53 to −5.72 points. A model can agree more closely across views by compressing its predictions toward the middle.

The v6 portrait model measured each of six widths relative to both shoulder-to-hip length and the outer shoulder outline. The model required stable measurements across at least three of five sizes. We trained a ridge regression on 902 full frames and 716 crops, giving each adult equal total weight. We kept the technically selected original frame fixed when testing its crop.

| Selected views before range checks | Adults out of 106 | Original photo MAE | Portrait MAE | Portrait minus original [95% interval] |
|---|---:|---:|---:|---:|
| Full frame | 105 | 3.73 | 3.53 | −0.20 [−0.66, +0.26] |
| Fixed 240 × 320 crop | 81 | 4.90 | 3.73 | −1.17 [−1.82, −0.54] |
| Same region from the 4K source | 70 | 4.46 | 3.64 | −0.81 [−1.51, −0.11] |

The improvement was clearest on crops. In a separate repeatability check, 351 of 1,427 supported crop pairs that agreed within one point missed the BIA reading by at least five points on **both** views. Weighting each of the 81 adults with close pairs equally gave a rate of 25.0% [16.5%, 33.8%].

## Does learning shape without body-fat labels help?

We used paired binary masks from [BodyM](https://registry.opendata.aws/bodym/). The training split yielded 4,356 distinct front masks and 3,662 distinct side masks from 1,603 of 2,018 people. A linear model learned to predict four side widths from 24 frontal widths, using the mean of each person's distinct side profiles as the target. No body-fat labels or demographic attributes entered this stage.

| Shape task | People retained | Training mean MAE | Learned shape MAE |
|---|---:|---:|---:|
| BodyM test A | 87 of 87 | 0.05171 | 0.02884 |
| BodyM test B | 335 of 400 | 0.06174 | 0.03695 |

These errors are fractions of approximate torso length. No supplied person key overlapped training and testing. The test sets shared one key and are reported separately. Standing height defined approximate shoulder and hip levels in the masks, whereas photographic inference uses detected landmarks. The four outputs serve as learned features, and their performance on masks alone cannot establish BIA accuracy.

We froze the shape projection and added its four features to the twelve portrait measurements. In each outer training fold we used four inner participant folds to choose ridge strength and a penalty on within-person variation. The criterion weighted single-view and session MAE equally across people and framings. Every outer v7 fit chose zero additional agreement penalty. The original v6 portrait comparator retained its fixed ridge penalty of 0.03.

### Comparisons on the same supported views

We required at least two distinct frames per adult in each framing. Before this minimum, v6 supported 857 crops and 910 full frames. Requiring support from both v6 and v7 retained 846 crops and 888 full frames. Removing singletons left 841 crops forming 3,944 pairs and 881 full frames forming 4,161 pairs. These pairs are correlated.

For each person, the single-view column averages errors over all eligible individual views in the comparison. The two-view column averages the absolute errors of all distinct pair means. The session column uses the mean of all views from that recording. Each person contributes equally. The gap is the mean absolute difference between paired estimates.

| Framing and fit | Adults | Single MAE | Two-view MAE | Session MAE | Pair gap | Session P90 |
|---|---:|---:|---:|---:|---:|---:|
| Crop · v6 portrait | 97 | 3.867 | 3.768 | 3.715 | 1.772 | 7.210 |
| Crop · v7 hybrid | 97 | 3.817 | 3.736 | 3.670 | 1.729 | 7.611 |
| Full · v6 portrait | 99 | 3.687 | 3.608 | 3.539 | 1.592 | 7.127 |
| Full · v7 hybrid | 99 | 3.691 | 3.603 | 3.543 | 1.554 | 7.098 |

The hybrid improved session error on crops for 52 adults and worsened it for 45. On full frames, the session MAE difference was +0.004 [−0.132, +0.135]. Neither framing established a clear advantage for the hybrid.

For v7, averaging two crops reduced MAE by 0.081 [0.048, 0.121] versus a random supported crop. Using all available crops reduced it by 0.147 [0.080, 0.224]. When all views share a reference, the absolute error of their mean cannot exceed their average absolute error. The comparison measures the size of that reduction. It does not establish that averaging beats selecting a high-quality frame.

### Separating the learned features from other model changes

These comparisons use the same 97 adults and 841 crops. The controls were evaluated on the v6 and v7 intersection without additional control-specific filters. The last control removes the learned features and refits the regression at the penalties selected for v7.

| Control | Session MAE | v7 minus control [95% interval] |
|---|---:|---:|
| Training mean | 5.245 | −1.575 [−2.230, −0.902] |
| Original v6 portrait | 3.715 | −0.045 [−0.184, +0.095] |
| Twelve measurements with independent tuning | 3.699 | −0.030 [−0.165, +0.110] |
| Twelve measurements plus 24 raw outline widths | 3.688 | −0.018 [−0.117, +0.076] |
| Twelve measurements at v7 penalties | 3.742 | −0.073 [−0.218, +0.073] |

## Systematic errors and limits

| Session bias by measured BIA | Lowest third | Middle third | Highest third | Overall |
|---|---:|---:|---:|---:|
| Crop · v6 portrait | +3.98 | +0.73 | −4.60 | +0.08 |
| Crop · v7 hybrid | +4.08 | +0.92 | −4.30 | +0.27 |
| Full · v6 portrait | +3.29 | +0.25 | −5.25 | −0.57 |
| Full · v7 hybrid | +3.12 | +0.09 | −5.35 | −0.71 |

Both models overestimated lower readings and underestimated higher ones. Opposing errors masked each other in the overall average. These thirds are retrospective descriptions based on measured BIA within each comparison. A future photograph alone cannot identify which correction to apply.

**Calibration over time remains untested.** A measured baseline can set a personal offset, but this leaves the difference between photo means unchanged. In 87 adults with eligible early and late pairs of crops from the same recording, the mean absolute shift was 1.22 points. In a fixed subset of 58 adults with eight supported crops, increasing each set from one to four views reduced apparent movement from 1.67 to 0.85 points. These are same-recording controls. Repeated visits with new measurements would be needed to assess real change.

**Coverage outside the studio was limited.** On 299 [ARA torso crops](https://huggingface.co/datasets/MasterMIARFID/gold_label_male_torso_dataset), detector retries recovered one additional image among 150 development images. It failed after a 3% resize. Only two of 149 held-out images met the geometry criteria with or without retries. The split was by image because person grouping was unavailable. We ignored all automated body-fat labels and used this set only to evaluate measurement coverage.

The reference was device-estimated BIA. The study provides no DXA validation or accuracy estimate for ordinary photographs. Clothing, pose, framing and lighting can affect every view in the same direction. Neither low average bias nor agreement between photos is a reliable estimate of an individual's error.

## What happens when the full torso is hard to measure?

A separate v6 model used the lower outline alone when the portrait geometry failed. Across both framings, its MAE on 529 supported observations from 96 adults was 4.42 points, compared with 5.09 for the training mean. The difference was −0.67 [−1.14, −0.19]. On crops alone it was −0.47 [−0.96, +0.04].

Only 39 adults supplied a supported lower-outline view with failed portrait geometry. No supported lower observation had a raised-arm or asymmetric-arm flag. The overall error cannot tell us whether this method works on those poses. We excluded lower-outline estimates from all portrait session averages. See the [separate view study](v6/results/angles_study.json).

## Studio data sources

The studio analysis used the [recordings and target descriptions on Zenodo](https://doi.org/10.5281/zenodo.22195794) and the [physical fitness data on OSF](https://doi.org/10.17605/OSF.IO/EFD2M). The shape and coverage datasets are linked in their respective sections. All results here summarize groups.

## Same-person consistency

[V22](v22/README.md) learned a bounded residual correction on inner held-out predictions. It reduced error among women with low measured BIA, but raised error among other women. [V23](v23/README.md) found that selecting by a low measurement can generate apparent overestimation even in a simulation centered on the predictions. This limits conclusions about a particular person from membership in a measured subgroup.

[V24](v24/README.md), [v25](v25/README.md) and [v26](v26/README.md) used five folds with all views from an adult held together. Of 106 adults, 100 had multiple complete frames and the four primary comparisons accepted the same 96. The 86 with four frames each supplied three partitions into disjoint pairs. We averaged the three absolute differences within each person before averaging over people.

* V25 decreased mean pair disagreement from 1.50 to 1.04 points versus v24. Error for nine women with measured BIA below 20% increased from 2.10 to 2.57.
* V26 used visibility checks and region dropout. The initial rule left only 28 of 389 abdominal features. After seeing this result, we tested a waist outline rule that retained 385. Its pair disagreement was 1.38 points, with a paired reduction versus v24 of 0.124 points and a descriptive 95% bootstrap interval of 0.019 to 0.235.
* For that follow-up the lean-group error change versus v24 was +0.009 points, with a 95% interval of −0.158 to +0.173. Overall error rose by 0.123 points and error for the other 38 women rose by 0.269. Both mask variants missed the prespecified error tolerances.

The bootstrap holds predictions fixed. Ten further partitions reuse these people. Estimating change across visits would require repeated visits and paired reference measurements. No social-media or competition photo provided a training target. Individual case results and fitted weights stay private.

## Partial views and coverage

[V27](v27/README.md) tested whether local body regions could support estimates when the entire torso was unavailable. The earlier portrait screen supplied the timestamps. Both models received 960 × 540 inputs. V26 Outline retained its original fitted transformations and visibility masks. V27 was trained at this resolution and allowed partial views. The shared 96 adults differ from the original high-resolution comparison.

| Paired metric in percentage points | Adults | V26 Outline | V27 | Change and 95% interval |
|---|---:|---:|---:|---:|
| Mean absolute error against BIA | 96 | 3.13 | 3.36 | +0.22 [−0.14, +0.57] |
| Mean gap between disjoint pairs | 86 | 1.34 | 1.05 | −0.29 [−0.46, −0.11] |

The additional ten cases averaged 4.77 points of absolute error. For the ten shared women with measured BIA below 20%, error increased from 3.02 to 4.09 points. A first fit informed the final regularization and training weights. The comparisons are exploratory.

Within v27, the full set versus the first frame changed MAE by −0.12 points [−0.32, +0.08] on 106 adults. For real upper and lower crops from separate times, just two of 100 pairs contributed both views. We cannot conclude that adding a complementary photo improves accuracy. The 10,000-draw intervals resample adults and hold model fits fixed. Changes use unrounded scores. The v26 pair comparison uses diagnostic scores within accepted sets.

In the ARA coverage check, 94 of 299 photos met the initial v27 evidence requirements and 74 passed at both sizes. No body-fat estimates were calculated on ARA. Studio and field upper-body RGB features were perfectly separable in the image-source test. This limits generalization claims. [Methods](v27/PROTOCOL.md) · [Rounded results](v27/results.json)

## Adaptive sampling

The [v28 frame-count study](v28/README.md) found diminishing returns after the first few frames. [V29](v29/README.md) then tested whether view selection and early stopping could reduce work without materially changing average error. Both use the same person-disjoint fits and the same 952 eligible studio timestamps across 106 adults. MAE is in percentage points against Tanita BIA.

| Playback method | Checked | Contributed | MAE |
|---|---:|---:|---:|
| V28 first eight or fewer | 711 | 701 | 3.527 |
| V28 all available | 952 | 937 | 3.509 |
| Stopping only | 730 | 720 | 3.528 |
| Selection only | 952 | 502 | 3.523 |
| V29 both changes | 926 | 500 | 3.525 |

V29 retained all 106 adults. Its MAE changed by +0.016 points [−0.027, +0.059] against full v28. For 51 women MAE rose from 3.680 to 3.697. Among ten women below 20% measured BIA, it rose from 3.725 to 3.744, with a remaining positive bias of 3.60 points. Intervals use 10,000 paired adult resamples and are descriptive because the cohort has been reused. The two evaluation programs use different frame budgets. The main v28 comparison to v27 used up to four selected frames, while this comparison used up to 18.

## Multi-image estimation and visual ratings

[V30](v30/README.md) reduced overestimation in lean men while increasing overall error. [V31](v31/README.md) combined appearance and shape. The simpler multi-image branch of [v32](v32/README.md) achieved 3.362 points at normal stopping on 106 adults. We evaluated [v33](v33/README.md) at two fixed budgets to isolate the effect of additional frames.

| Four frames, MAE in BIA points | Adults | v31 | v32 | Gemini Neon High | v33 |
|---|---:|---:|---:|---:|---:|
| All | 93 | 3.25 | 3.29 | 3.41 | 3.09 |
| Men below 12% | 7 | 5.18 | 4.42 | 3.01 | 3.04 |
| Women below 20% | 8 | 3.98 | 4.18 | 4.91 | 3.93 |

The four-frame change from one frame for v33 was −0.46 points (paired 95% interval −0.83 to −0.09). Error for lean women barely changed with more frames. Their four-frame MAE moved to 4.08 when only the additional 63 adults were rated again and the model was refitted. The original 30 supplied all eligible lean cases. The [tables](v33/TABLES.md) report controls, bias, alternate folds, both directions of the batch holdout, uncertainty and adjusted tests.
