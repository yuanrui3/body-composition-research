# V28 · Regional evidence and frame count

Two renderings of a frame, at original and 94% scale, contribute to one observation. The estimator pools distinct observations within each area and source with geometric medians. A bounded correction uses inner held-out residuals, the score and a measure of waist foreground width. Each outer test adult is excluded from training and calibration. The full-body BIA error band widens by the magnitude of the correction. The score requires a clear upper torso and waist or hip evidence. An upper-only range has no displayed point.

## Accuracy and coverage

On the same preselected studio timestamps and 106 adults, MAE changed from 3.491 points with v27 to 3.505 with v28. The paired change interval was −0.080 to +0.106. Studio bands covered 89.6% of measurements with both versions. Among ten women below 20% measured BIA, MAE fell from 4.087 to 3.830. It rose from 3.557 to 3.666 across all 51 women. The small measured subgroup and cohort reuse limit interpretation.

Of 299 unlabelled ARA photos, input eligibility before score bounds rose from 94 to 111, including 66 with combined evidence. Decisions changed on 47 images after a 3% resize, down from 59. The ARA pipeline uses neither proxy labels nor body-fat predictions.

## How many frames?

We averaged absolute error across every subset of the same size for each adult with four preselected views. Each adult received equal weight. For 93 adults, mean error was 3.412, 3.343, 3.307 and 3.297 points at one through four frames. The paired change from one to four was −0.115 [−0.211, −0.024].

A second test used up to 18 eligible timestamps per recording. Among the same 68 adults with at least eight, error changed from 3.253 to 3.261 points going from four to eight frames in playback order. Among 30 with twelve, four to twelve changed MAE from 4.181 to 4.136. These groups differ. Compare counts within a group.

[Aggregate results](results.json) · [Sampling follow-up](../v29/README.md) · [Reproduction](../REPRODUCE.md#v28-and-v29)
