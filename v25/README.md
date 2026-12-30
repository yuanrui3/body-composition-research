# V25 • Same-person repeatability

V25 reduced disagreement between separately sampled views, but errors increased for lean women. Keep it experimental.

[Plan](PROTOCOL.md) · [Aggregate results](results.json) · [Five-region follow-up](ablation.json)

## Matched studio test

Each adult contributed one visit and one BIA reference. In five person-disjoint folds, 100 of 106 had at least two usable frames and the main models accepted the same 96. For each of the 86 accepted adults with four complete frames, form the three possible splits into disjoint pairs. Compute the absolute difference between the two pooled raw scores in each split, then average within person. This avoids reusing a frame on both sides of a comparison. Testing all pairs before pair-specific filtering avoids overstating repeatability by discarding the difficult pairs.

| Model | Mean pair gap | Within-person SD | Between-person SD | MAE all | MAE women measured below 20% |
|---|---:|---:|---:|---:|---:|
| V23 | 0.95 | 0.92 | 4.53 | 2.91 | 2.92 |
| V24 | 1.50 | 1.44 | 4.90 | 2.88 | 2.10 |
| V25 | 1.04 | 0.99 | 4.72 | 2.91 | 2.57 |

All values are percentage points. The pair gap improved for 70 of 86 adults. The mean reduction was 0.47 points with a 95% paired bootstrap interval of 0.35 to 0.58, holding predictions fixed. Frame SD fell for 84 of 96 adults. Comparing early versus late pairs only gave 1.36 versus 0.95. Simulated lighting and framing drift fell from 2.64 to 2.09 across the 100 complete adults.

In ten alternate partitions of the same people, mean pair disagreement fell from 1.55 to 1.06 and improved in all ten. Mean error for women measured below 20% rose from 2.13 to 2.63. The accuracy tolerance for this small subgroup was missed in all ten repeats. These are development comparisons, with no independent athlete cohort or ground truth for real changes across visits.

## Training

V24 applied the consistency penalty before residual calibration. V25 learns a linear adjustment after calibration to reduce the final within-person variance. The adjustment also penalizes movement of training-person means and drift under five simulated transformations. Each person has equal total weight. The sixth transformation remains held out. All support checks remain active, including v24's range checks. No saved identity, facial matching, or preceding prediction is required. The real-frame-only control gave a similar pair gap of 1.04.


An exploratory five-region refit omitted the thigh input. The stabilized version achieved a 1.00 point gap, accepted 95 adults and had 2.67 points of raw error for the lean group on the fixed sample.

See the [reproduction guide](../REPRODUCE.md#v22-through-v26) for dependencies and study order. The release excludes fitted parameters, case replays and individual records.
