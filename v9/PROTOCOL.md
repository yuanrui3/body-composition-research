# v9 evaluation plan

Early framing experiments informed the choice of projected torso length. The v8 studio results were already known. This is an exploratory reuse of the same 106 measured adults. Neither automated ARA labels nor held-out outcomes enter fitting.

## Primary question

Does a naturally rejected view add information when the v8 recalibrated joint estimate already qualifies? Use all eligible portrait crops in the original five adult folds. Full frames are a secondary comparison. Keep the v8 estimate when no supplementary evidence qualifies. Compare the same people before and after fusion, first across the full supported set and then among sessions where any band contributes. Include the number helped and harmed, signed bias and paired bootstrap differences in absolute error. At least 40 people are needed for an error comparison. Report smaller strata as counts.

* Preserve every v8 input and reference bound. No numerically rejected complete view can return via the partial route. Inspect only failures of the geometry screen, retaining frontal pose and visibility. Require arm-clear edges and at least two repeatable bands per supplementary view. Normalize by torso length. Require three scales for each of the original, 97% size, mirror and mirrored 97% versions. Bound deviation of every accepted value from the overall band median at 0.075 torso lengths. Transformations never count as new views.
* Restrict each observed ratio to training ranges for its band. Give the median of the qualifying supplementary views one vote per observed band against the number of complete inputs. Leave other features untouched. Compare a fixed update through the fitted joint model and a learned update. The primary learned update uses six masked standardized changes and no intercept. Fit a ridge correction to residuals from four participant-held-out training folds with penalty 0.30 and equal person weight. The correction is zero if there is no extra information. Refit all training-dependent steps within each partition. Never clip to stay in range.
* Repeat with two high-quality complete anchors as a small-set control. Stress-test coverage when only one complete view remains by applying the same fixed pooling rule to the clearest v7 view and comparing with that view alone. This is a separate control. Count the naturally occurring single-anchor cases and combinations with complete band coverage but no anchor. Neither can bypass the existing two-view inference requirement.

## Independent checks

Check ARA geometry without inferring labels or identities. Keep this separate from the measured studio benchmark. A second population with side-view silhouettes can test partial information under a different protocol. It cannot establish the accuracy of the frozen RGB estimator. Use only verified dated, permitted, same-visit adult media for an external score. Do not promote a correction on a small nominal gain.
