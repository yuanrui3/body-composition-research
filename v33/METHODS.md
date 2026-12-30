# v33 methods and release scope

[Evidence tables](TABLES.md) contain the full set of model variants.

## Data and fitting

The 106 consenting studio adults have Tanita BIA references and at least one eligible frame. Ninety-three have four. All four-frame lean cases are from the 30-person [original benchmark](../v31/README.md). The 63 additional four-view adults contain no qualifying lean cases. The single-frame run adds 13 adults with insufficient frames for a four-frame comparison. These are same-session estimates in a reused development population. They cannot establish longitudinal accuracy, agreement with DXA, or suitability for casual or competition photos.

For the local input we retained the v32 multi-image estimator with the v29 sampler. It combines calibrated v31 with pooled appearance, mean geometry and variation over up to four distinct contributors. All methods use the same offered source timestamps. Gemini saw scaled, anonymized grids from the [published face-obscured recordings](https://doi.org/10.5281/zenodo.22195794), credited to Třebický et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local sampler can discard frames. V33 does not infer sex, identity or measured leanness at prediction time.

Gemini’s direct estimates at each available budget were frozen from the [v32 comparison](../v32/README.md). Separate prompts scored arm definition, leg definition, veins, waist taper, midsection fullness and thigh fullness from zero to three, with unknown allowed. The original 30 ratings were reused. Two new blind tasks used the same rubric and images as the expanded percentages. The four-frame order was constant across sheets. The single-frame positions were shuffled independently. Ratings may reflect batch context, pose, clothing and lighting. No objective trait measurements validate these judgments.

Each outer fold omits its test adults from every fit. Five inner folds generate local training predictions for the error correction. A missing inner estimate is excluded from fitting only. Original coverage is checked independently on every test fold. For the separate 43-to-63 test the entire group of 63 was removed from all local and meta-model training. The reverse-direction test excludes all 30 original adults and all 13 with fewer than four views. Each supplemental split repeats the inner procedure.

V33 starts with 70% local prediction and 30% direct Gemini estimate. A standardized ridge regression learns residuals from these two values and the six ordinal observations with missing flags. Training means impute missing ratings, the scale floor is 0.5, the penalty includes the intercept, and corrections are capped at four percentage points. Adults below the training thresholds receive threefold weight. The primary model falls back to the local multi-image estimate if the external estimate or all six ratings are missing. A missing local estimate cannot be rescued by external inputs.

## Reading the controls

- **multi** is the retained local branch. **blend** is its uncorrected 70/30 average with Gemini. **intercept** adds only a training offset.
- **no_cues** retains both percentages and their calibration. Comparing it with v33 isolates the rating contribution. **no_direct** keeps local estimates and ratings while excluding the direct Gemini percentage. **local_recalibrated** is the corresponding local-only control.
- **visual25** gives 25% weight to the original style of visual regression fitted on the expanded sample. **shrink** substitutes the training mean for the regression. **observations** uses only the six ratings and missing indicators.
- **muscle_only** and **shape_only** retain both percentages and only the first or last three ratings. The six drop tests omit individual traits from v33. The unweighted, stronger-weight, stronger-ridge and weaker-ridge variants change one training choice each. The v32 adaptive blend uses full v32 and its original disagreement rule.

The 95% intervals resample held-out adults 10,000 times with replacement. The two-sided tests flip paired error differences, enumerating all signs for small groups and using 100,000 samples for the overall comparison. These describe fixed predictions. Cross-validation dependencies, prior reuse and provider variation limit interpretation. Corrected p-values apply only to the nine main comparisons. Other comparisons and overlapping threshold groups are diagnostics. A small p-value from a secondary test would need confirmation on different adults.


## Provider controls and release scope

We scored the first complete verified Neon High responses. One attempt to finish a stalled request used Flash. We excluded that version and a saved response with conflicting mode information. The successful retry and the repeat chat used the Neon High setting. We froze all direct estimates and the first 30 sets of ratings for the repetition. Only the other 63 four-view ratings changed. The interface does not provide an immutable backend version.

The plan required a reduction of at least 0.5 points with Holm-adjusted p below 0.05. Promotion also required improvements in both lean groups against both local predecessors, no overall or coverage loss and independent replication of the rating benefit. V33 did not qualify. The extra folds, alternate thresholds, within-batch shuffles and reverse holdout are exploratory checks. See the [reproduction guide](../REPRODUCE.md#v30-to-v33).
