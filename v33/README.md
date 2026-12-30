# v33 · Multi-image estimation with Gemini visual ratings

**Keep v33 in research.** With four frames it reduced mean absolute error substantially for lean men compared with v31 and v32. Error for lean women was almost unchanged from v31. No primary comparison passed the preselected threshold after accounting for nine tests. The extension and its local models are unchanged.

[Evidence tables](TABLES.md) · [Methods](METHODS.md) · [Aggregate results](results.json)

## What changed

V33 retains the local multi-image branch from v32. It starts from 70% local prediction and 30% direct Gemini Neon High prediction. A second model learns how to correct that estimate from the two predictions and six visual ratings. It gives more training weight to lean adults and caps the correction at four points. The inference path uses images and anonymous visual results. It has no input for measured sex or leanness. A separate version uses the local model and six ratings without the direct Gemini percentage.

The direct percentages are the saved blinded v31 and v32 responses. The original 30 visual rating sets were supplemented with new Neon High ratings for 76 single-frame and 63 four-frame cases. The same 93 adults had both budgets. Each cell below is one frame → four frames, in mean absolute percentage points against Tanita bioimpedance. Lower is better.

| Group | Adults | v31 | v32 | Neon High | v33 |
|---|---:|---:|---:|---:|---:|
| All | 93 | 3.43 → 3.25 | 3.48 → 3.29 | 4.02 → 3.41 | 3.55 → 3.09 |
| Men below 12% | 7 | 5.88 → 5.18 | 5.31 → 4.42 | 5.04 → 3.01 | 4.42 → 3.04 |
| Women below 20% | 8 | 3.88 → 3.98 | 3.99 → 4.18 | 5.14 → 4.91 | 3.92 → 3.93 |
| Women above training median limb muscle index | 24 | 4.51 → 4.19 | 4.61 → 4.06 | 4.38 → 3.43 | 4.32 → 3.48 |

The last group overlaps the BIA-defined groups. Higher limb muscle index means arm and leg muscle mass divided by height squared exceeded the training female median. There were no independent lean cases with four frames. The cohort has been used before and the BIA references have their own uncertainty.

- **Adding frames** reduced v33 error by 0.46 points on average (paired 95% interval for four minus one −0.83 to −0.09). It reduced error by 1.38 for lean men and changed error by +0.01 for lean women. At four frames 76 of 93 estimates were within five points, including six of seven lean men and six of eight lean women.
- **Lean men** improved in seven of seven comparisons with v31 and six of seven with v32. The 2.15-point reduction versus v31 had an unadjusted two-sided p of 0.0156 and a Holm-adjusted p of 0.141. The reduction versus v32 was 1.38 points with adjusted p of 0.25. V33 still overestimated five of seven men and had virtually the same error as direct Gemini.
- **Lean women** had a 0.045-point reduction versus v31 and 0.252 versus v32. V33 overestimated seven of eight with a mean signed error of +3.91 points. Direct Gemini overestimated all eight. The larger sample of 24 women with higher muscle index saw a 0.58-point reduction versus v32. That finding does not establish accuracy for lean competitors.
- **Single-image coverage** was 106 of 106. On all adults v33 scored 3.67 against 3.61 for v31, 3.66 for v32 and 4.30 for Gemini. V33 scored 4.75 on all 11 lean men and 3.35 on all 10 lean women. The 13 extra single-frame cases explain why those numbers differ from the matched table.

## Did the six ratings help?

The cleanest comparison keeps both percentages, weights and regression fixed and removes the six ratings. Four-frame error increased from 3.09 to 3.23 overall, 3.93 to 4.23 for lean women and 3.04 to 3.39 for lean men. The effect of adding ratings for lean women was −0.30 (unadjusted paired bootstrap interval −0.55 to −0.06). Five improved and three worsened.

There are reasons for caution. In 777 of 2,000 shuffles within the same image batch and test fold, randomly reassigned ratings matched or beat v33 on lean women. Moving the female evaluation cutoff to 22% reduced the gain to 0.07 points among 14 women. The same ratings reduced single-frame error by only 0.06 points among all 10 lean women. These checks leave substantial doubt about the benefit of image-specific ratings in this group.

| Four-frame experiment | All 93 | Lean women | Lean men |
|---|---:|---:|---:|
| V33 | 3.09 | 3.93 | 3.04 |
| Without visual ratings | 3.23 | 4.23 | 3.39 |
| Without direct Gemini percentage | 3.06 | 3.94 | 3.36 |
| Keep only taper, midsection and thigh ratings alongside both percentages | 3.10 | 3.74 | 3.29 |
| Keep only arm definition, leg definition and veins alongside both percentages | 3.17 | 4.41 | 2.92 |
| Ratings regression alone | 3.67 | 2.97 | 5.47 |
| Uniform training weights | 3.02 | 4.62 | 3.54 |
| Fivefold lean training weight | 3.18 | 3.67 | 2.94 |

Shape ratings looked more useful for lean women and muscle ratings for lean men. A model chosen by measured subgroup would require information unavailable at inference. The 25% visual regression yielded 4.05 points on lean women, about the same as shrinking toward the training mean (4.02). The ratings-only regression's low lean-women error came with large losses on men. All alternatives remain exploratory. The [full tables](TABLES.md) include 26 methods and controls, six individual trait removals, threshold changes, error distributions and bias.

## Robustness

**[Repeat Gemini ratings](results.json).** In a separate Neon High chat, exactly 318 of 378 ratings matched on the 63 additional four-frame adults (84%). Thigh fullness matched least often, at 42 of 63. Replacing just those ratings and refitting v33 moved individual predictions by 0.39 points on average across all 93 people. Overall MAE changed from 3.09 to 3.07, lean men from 3.04 to 2.98, and lean women from 3.93 to 4.08. The original lean adults' own ratings and all direct estimates were fixed. Even this indirect change reversed the small lead over v31 in lean women. This rerun tests sensitivity to the training ratings. It provides no new lean participants.

Across [five additional fold assignments](TABLES.md#stability-checks), average v33 errors were 3.09 overall, 3.92 for lean women and 2.98 for lean men. Removing the six ratings worsened average error for lean women in all five reruns. These reruns share the same adults, images and ratings.

The [63-person holdout](TABLES.md) contained no lean adults. When the other 43 supplied all training examples, v33 scored 4.29 against v32 at 3.92 and Gemini at 3.37. In the [reverse test](TABLES.md#reverse-holdout), training on the 63 adults outside the lean groups and testing on the original 30 increased v33 error on lean women to 5.90 and on lean men to 5.09. The training population matters. More frames from the same people cannot resolve the missing independent lean validation.

## Next validation

Retain the multi-image core and compare the simpler shape-rating branch against v33 and its no-rating control on new lean adults. Freeze the model before scoring. Use the same frames for every method and obtain same-visit measurements. Avoid using these thresholds as clinical cutoffs. Four views from one recording do not test real change over time.

**Why the sample size matters.** With seven adults, even a unanimous improvement can only reach 2/128 = 0.015625 in an exact two-sided sign-flip test. The first of nine Holm comparisons needs a p-value at or below 0.00556. In this run the strongest comparison was already at the seven-person limit.

As a rough planning example, targeting a 0.5-point reduction against v32 with 80% power, two-sided family error 5% and nine tests gives about 44 lean women and 63 lean men. The calculation uses the observed participant-level standard deviations of the paired error differences (0.91 and 1.10 points) and a normal approximation with a Bonferroni threshold. These are uncertain planning estimates from very small samples. The difference against Gemini was more variable and would require substantially more participants under these assumptions. Repeating the same subjects does not increase the independent sample size.
