# V22 • Correcting overestimation in lean women

Keep v22 experimental. The correction helped 8 of 9 women with a bioelectrical impedance analysis (BIA) reading below 20%. It also lowered the predictions for 31 of 38 women with higher readings, many of whom were already underestimated. Error increased for women overall.

## What changed

The [protocol](PROTOCOL.md) fixes the threshold, training weights and adjustment limit. The new regression learns the difference between a training participant’s BIA reading and a v21 prediction made without that participant. Inner training folds refit v21 including its image projection. Outer folds hold out entire people for evaluation. Women with BIA below 20% receive triple weight in the regression. At inference the correction uses six projected image regions and the v21 score. The largest possible adjustment is two percentage points in either direction. Both models use the same frames and v21 appearance and range checks. V22 also checks the adjusted value against the reference range.

The 20% cutoff defines the research subgroup. Conditioning on a low measured value can make overestimation appear larger through regression toward the mean. Group membership is unknown at inference. Neither the Reel, the Finnish panels nor user feedback contributed training targets.

## Original five folds

Both versions produced results for the same 96 of 106 adults. Of 100 adults with complete views, four failed the model checks. All errors below are percentage points against BIA. Positive bias means overestimation.

| Group | Paired adults | V21 MAE | V22 MAE | V21 bias | V22 bias | Scores lowered |
|---|---:|---:|---:|---:|---:|---:|
| Women, measured below 20% | 9 | 2.60 | 2.08 | +2.60 | +2.02 | 9 |
| Women, measured at least 20% | 38 | 2.52 | 2.78 | −0.69 | −1.09 | 31 |
| All women | 47 | 2.53 | 2.65 | −0.06 | −0.50 | 40 |
| Men | 49 | 3.12 | 3.13 | −0.22 | +0.05 | 12 |
| All | 96 | 2.83 | 2.89 | −0.15 | −0.22 | 52 |

V22 still overestimated eight of the nine lean women. The paired MAE change was −0.52 points with a descriptive 95% bootstrap interval of −0.70 to −0.32. This interval holds model predictions fixed. It omits training and subgroup selection uncertainty. Equal weighting gave 2.66 MAE for these same nine. Subtracting two points from every estimate gave 1.72 for these nine, but increased MAE across the same 47 women from 2.53 to 3.19. The blanket rule retained only 95 adults overall.

## Sensitivity checks

* Across ten additional five-fold partitions of the same cohort, mean MAE for women measured below 20% fell from 2.43 to 2.01. It rose from 2.45 to 2.71 for the other women. Both patterns occurred in all ten partitions. This reuses a development cohort and provides no independent replication.
* With all 100 complete inputs before filtering, MAE for the ten women measured below 20% fell from 2.91 to 2.37. Overall MAE rose from 2.96 to 3.02. On v21's held-out lighting and framing simulation, mean absolute single-view score drift rose from 2.41 to 2.88.

See the [reproduction guide](../REPRODUCE.md#v22-through-v26) for dependencies and study order. The release excludes fitted parameters, case replays and individual records.
