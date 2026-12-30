# V27 study design and analysis history

This account distinguishes the initial development plan from follow-up analyses. The study was exploratory. There was no independent confirmation cohort.

## Inputs and comparison

* Reuse the studio recordings, matched Tanita MC-980 BIA readings and participant order from the earlier studies. Use five folds with all observations from one person together. Use the first frame and up to four evenly spaced portrait-eligible timestamps selected in [v20](../v20/replay.py).
* Compare against v26 Outline on its original support set and on a separate 960 × 540 replay. For the replay, reconstruct the original fold fits, verify their original scores, and reuse the aligned visibility masks. Change the input resolution of the RGB features. Record failure counts and compare error only among shared cases. Report the common-resolution comparison publicly.
* Re-detect landmarks on physical upper, lower and portrait crops. Compare actual crops from two times with a control where upper features are removed from one full frame and lower features from the other. Count pairs for which both timestamps supply nonzero weights.

## Regional model

1. Require repeatable shoulder or pelvic anchors after padding retries. Check scale, local orientation, foreground, sharpness, limb overlap and local shape. Treat retries as one observation. Reject ambiguous detections.
2. Use five masked windows with the frozen [v18 encoder](../v18/README.md). Combine the four highest-quality observations per region, including ties at the cutoff. Weight by squared quality. One input can supply multiple regions. No scores or labels influence view selection.
3. Fit ridge regression on full sets, individual views, real crops and simulated missing regions. Include explicit presence flags. Normalize training contributions by adult. The initial regularization factor was 0.018 times the number of contributing adults.
4. Within each training partition, compute cross-fitted absolute residuals with at most one observation per person and visibility tier. Choose the 90th percentile at the one-based rank `min(n, ceil(0.9 × (n + 1)))`. Require at least 20 adults and lower MAE than the training mean for that tier. Withhold predictions outside the training target range. A weaker tier cannot have a narrower band than a supported combined tier.

## Follow-up analyses

The initial fit had substantial error in women with measured BIA below 20%. A second fit reduced the regularization factor to 0.004 and upweighted those training examples fourfold. We retained it after observing improved overall and lean-group MAE on the original v26 support set and retaining at least 95% of full-case coverage. Across all 106 preselected studio sets, MAE changed from 3.72 to 3.49 points. Field scores did not inform this choice. The same studio folds informed selection and evaluation.

The paired intervals were added after fitting. Resample adults with replacement 10,000 times using seed 2702, keeping both predictions together. Take the 2.5th and 97.5th percentiles of the mean change. For the pair analysis, average the three disjoint splits within each person first.

## Field processing

Check the ARA images individually at the first decoded size and 97% scale. Compare eligibility before score bounds. Exclude proxy labels, grouping and predictions. For the source check, use upper features from 94 studio crops and 74 field images with repeatable upper evidence. In each of five folds, project held-out features onto the difference in training means between sources. Pool within-fold cross-source rankings using the [v20 procedure](../v20/coverage20.py). Field folds are split by image because person identifiers are unavailable.

Keep all media, intermediate features, case replays, fitted parameters, fold summaries and individual scores private. The published summary includes one resolution comparison and suppresses small-group error details.
