# Model card · v6–v33

## Purpose and boundaries

These models support research into repeatability, framing and the errors of photo-based regression against a specific bioimpedance device. The outcome is an estimate of a device reading in percent. No paired DXA comparison or independent ordinary-photo accuracy study is available. The original recordings show adults in fitted sportswear in a controlled studio. The models have no established use for children, diagnosis, nutrition or treatment decisions, screening, or ranking people.

For v6 and v7, input files should show one consenting adult with visible shoulders through the upper hips. Keep face images, measurements, metadata, video and predictions local. The software does not establish consent, verify age, recognize people or confirm visits. Do not use it for covert assessment. Multiple-person checks can miss a second person.

## Model families

- **v6 studio.** A local pose model aligns the shoulder and hip midpoints. Visible edges and arm separation yield six widths relative to projected shoulder span. Separate models use one selected frame or a pooled video profile. Optional augmented fits use complete reported age and sex, height and weight. These are separate from image-only fits. The studio CLI requires an explicit research request and confirmation of the studio protocol.
- **v6 portrait.** Measure six widths relative to shoulder-to-hip length and again relative to outer shoulder width. Take medians across accepted sizes. Standardize using training adults and apply ridge regression. The model uses 12 image features. Neither a person's records nor other photos enter the individual estimate.
- **v6 lower outline.** The optional view study can substitute a separate eight-feature regression when portrait geometry fails. The exterior can include clothing or a touching arm. Numerical range failures never trigger substitution. The lower fit had 4.42 points MAE on 529 supported observations from 96 adults across framings. Only 39 adults supplied supported lower observations after a failed portrait check. No supported lower observations had the raised-arm or asymmetric-arm flags. Its overall error cannot be applied to those poses.
- **v7 hybrid.** A linear projection learned from BodyM masks maps 24 exterior widths to four predicted side-outline features. The BIA regression combines those features with the 12 portrait features. The final fit selected a ridge penalty of 0.30 and a within-person penalty of zero. The four outputs are proxies for shape. No side photo is required at inference. Neither the arm vessel score, shading score nor facial measurements contribute to these predictions.

## Later experimental models

* [v8](v8/README.md) trains on sets of views, recalibrates predictions on inner held-out adults, and compares interval widths. A session requires multiple distinct supported views. A narrow spread between estimates does not establish accuracy.
* [v9](v9/README.md) can supplement a complete session using visible bands from partial photos. The gain was negligible. The [external evaluator](v9/external.md) keeps test methods separate and reports aggregate coverage on small groups.
* [v10](v10/README.md) fits a correction using visible lower hips and thighs. The photo command reports eligibility without individual percentages. [Matched framing](v10/change/README.md) reduced drift during a single recording. The paired-visit evaluation kit has not been tested on actual MetabolicMosaic visits.
* [v11](v11/README.md) contains exploratory shoulder-based fits for a specific cropping experiment. In the secondary area method, 32 of 51 women and 13 of 55 men had supported inputs. Their mean signed errors were −1.92 and +3.17 percentage points, respectively. This method performed worse than v7 on longer portraits with shared support. Keep the fits out of automatic fallback decisions.
* [v12](v12/README.md) compares front and near-side stills from a single visit. Camera calibration and exact yaw are unknown.
* [v13](v13/README.md) fits an upright torso and hip surface from multiple angles. Dimensions are relative to torso length and include clothing. Treat exported geometry as private participant data.
* [v14](v14/README.md) compares records alone with the same records plus six shape descriptors. It requires explicitly supplied adult age, recorded sex, height and weight. Weight and reference body fat came from the same worksheet. Supplying guessed values or estimating demographics from appearance falls outside the study.

These commands report geometry by default. Numerical output requires explicit confirmation of the original studio protocol and research mode. Neither a successful reconstruction nor a matching resolution establishes accuracy on new images.

The [walking transfer test](v11/walk/README.md) uses newly fitted side-silhouette regressions. Its deliberately extrapolated results expose failure outside the training range. The [measurement simulation](v11/noise/README.md) propagates shape measurement errors through anthropometric regressions. Neither study establishes the accuracy of the RGB photo models.

## V30 to v33

The public readouts cover calibration, pooled regional descriptors and optional regression on six visual ratings and a direct external estimate. The primary v33 estimator depends on externally supplied values. No provider integration runs here. Predictions of leanness were particularly sensitive to the training distribution. With 63 additional adults held out together, v33 averaged 4.29 points of absolute error versus 3.92 for v32. No independent lean validation or deployment is claimed. See the [methods](v33/METHODS.md) and [results](v33/README.md).

## V28 and v29

[V28](v28/README.md) combines two renderings of a single frame, then pools regional observations across views and sources. Its limited upper-body tier only supports an experimental range. The correction uses the prediction and local silhouette geometry. Group labels affect training and evaluation only.

[V29](v29/README.md) selects views online and can pause sampling. A stable estimate can still be wrong. The operator must verify the same consenting adult and visit across all inputs. The model has no identity tracking. The 64-input safety limit was tested with synthetic data. The measured cohort supplied at most 18 eligible frames per person. Neither model establishes longitudinal accuracy or validity outside the studio.

## V27 regional model

[V27](v27/README.md) processes one or more distinct views of a consenting adult at one visit. The operator must establish consent and group the views. The model uses local landmarks and foreground features, and can pool different regions across views. Occlusion, clothing, camera angle and framing can still distort the result. The studio timestamps had already passed portrait screening. The nonstudio evaluation only checked inputs.

The combined tier requires an upper torso plus a waist or hip region. Limited upper evidence can yield a range alone. The pelvic-only tier had insufficient calibration data. Bands summarize studio errors and have unknown coverage on everyday photographs. On ten women below 20% measured BIA, mean absolute error rose from 3.02 to 4.09 points in the matched resolution comparison. The subgroup helped motivate tuning. It provides no independent test of that tuning.

## Experimental models through v26

The [calibration and repeatability studies](RESULTS.md#same-person-consistency) use one BIA measurement per adult. V26 takes up to four different views from one visit. It gates regional features with a clothing parser, pose landmarks and heuristic occlusion checks. It still needs the broad torso appearance to match the training distribution. Segmentation errors and changes in which regions are visible can alter the score. Accuracy in the small lean group remains uncertain. No version has established accuracy for competitive athletes, unconstrained media or change between visits.


* [v15](v15/README.md) pools partially visible torso widths. Its rotation study uses synthetic projections. [v16](v16/README.md) tested forearm appearance on selected stills without direct muscle-definition or visible-vein ratings.
* [v17](v17/README.md) uses BodyM silhouette pretraining. [v18](v18/README.md) uses a frozen ResNet feature extractor. [v19](v19/README.md) checks how consistently the pose can be recovered under framing changes.
* [v20](v20/README.md) combines six aligned regions with a pairwise ordering term. [v21](v21/README.md) learns to suppress directions associated with five synthetic image transformations. The main estimator requires two distinct supported captures. Never substitute two crops of one photo. The upper-body experiment uses a separate single-photo regression.
* For v15–v33 this release includes research implementations and aggregate statistics. Refitting needs authorized source data. We omit fitted weights from these versions, participant-level arrays, study photographs, galleries and feedback. Never commit private rerun outputs.

The studies reuse a small studio cohort. The full v21 model improved simulated stability, yet rejected more adults. Lean women remained overestimated. The 299-image coverage test includes no verified body-fat references. None of these models is validated for clinical use, individual health judgments, monitoring change or deployment on social media.

## Interpretation and failure modes

The v7 quality check measures five resizes of the same photo. It requires stable measurements from at least three, complete edges and a consistent silhouette. A successful check alone gives no evidence about the accuracy of an estimate. Additional research-mode checks require fitted feature ranges, output ranges and compatible model files. The v7 comparison requires support from the v6 portrait comparator. Retries of the pose detector provide diagnostics only.

- `quality_check_only` reports technical eligibility without an estimate.
- `research_only` identifies experimental values. Read the per-image status and the session status separately.
- `withheld` means the requested result could not be supported. A missing value is never zero. In some cases only v6 has a value.
- The optional session mean averages unrounded paired scores. `used_inputs` is one-based. The spread is the maximum minus minimum in percentage points. Duplicate decoded images and multiple-person detections block pooling. Re-encoded copies can evade duplicate detection.

Framing, clothing, perspective, visible boundaries and arm position can change a prediction. Two images can share an error in the same direction. Repeated photos cannot determine an unknown personal offset. The separate measured-baseline experiment has only a same-recording control. It has no longitudinal validation.

## Evaluation scope

The BIA models used one set of 106 matched adults for development. The portrait models used 1,618 training observations and weighted each adult equally. Cross-validation separated people before fitting. Skin, clothing, pose and imaging conditions were not exhaustively represented. The v6 studio group audit uses the categories recorded in the source survey. No reported race or ethnicity data were available for that audit. No demographic category was inferred from the images.

On the 97 adults with repeated, mutually supported crops, v7's session MAE was 3.67 percentage points and its 90th percentile absolute error was 7.61. Bias was +4.08 points in the lowest measured third and −4.30 in the highest. These group summaries cannot establish an individual confidence interval. The [report](RESULTS.md) gives coverage, comparison groups, paired uncertainty and ablations.
