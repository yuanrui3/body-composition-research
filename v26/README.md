# V26 • Visibility and same-person consistency

**Experimental.** Neither v26 rule met the [development criteria](PROTOCOL.md). Keep v24 as the lean accuracy reference and v25 as the repeatability reference.

[Original analysis](results.json) · [Waist outline follow-up](outline_results.json) · [Shared regions diagnostic](shared_results.json)

## What changed

1. Combine local SegFormer B2 clothing labels and pose landmarks in shoulder-to-hip coordinates. Separate arms, hands, torso and legs.
2. Flag coverage by garments, overlapping limbs and possible equipment. The equipment rule uses long edges near the grip, hand alignment and accessory labels. Mask quality has no annotated test set here. The 54 equipment flags across 395 studio frames warrant caution about false positives.
3. Exclude unreliable regional features per frame. Pool each retained region over its available observations, center and scale each block, zero absent blocks and rescale by the square root of six divided by the number present. This rejects whole features. The underlying image windows overlap, so occlusion can still influence neighboring features. The broad torso remains mandatory for the appearance check even when excluded from regression.
4. Include two additional random masks per training adult, dropping up to three available regions while preserving at least two. Penalize deviations from the person mean with weight 0.55. Fit a bounded correction on inner held-out predictions with fourfold calibration weight for women with BIA under 20%. Sex and BIA enter training only.

The original rule excluded the abdominal channel in 361 of 389 frames from adults with multiple views. After examining studio results we tested a second rule retaining shape through clothing when the waist has continuous bilateral edges and no substantial draped garment. This left four exclusions. We froze both versions before the case replays. There is no identity recognition or prior stored estimate.

## Matched studio comparison

One visit per adult, BIA reference, five person-disjoint folds. Of 106 adults, 100 had multiple complete views. All four predictors supported the same 96. The lean group consists of nine women whose measured BIA was below 20%. There were 38 other women. All values below are percentage points.

| Version | Pair gap | Within-person SD | Between-person SD | Overall MAE | Lean women MAE | Other women MAE |
|---|---:|---:|---:|---:|---:|---:|
| v24 | 1.504 | 1.439 | 4.900 | 2.882 | 2.102 | 2.771 |
| v25 | 1.039 | 0.991 | 4.715 | 2.910 | 2.573 | 2.809 |
| v26 | 1.447 | 1.380 | 4.904 | 2.988 | 2.255 | 2.936 |
| v26 outline | 1.380 | 1.321 | 4.857 | 3.005 | 2.111 | 3.040 |

Pair gap averages absolute differences between disjoint two-frame predictions over all three partitions for each of 86 adults with four frames. Raw within-session scores are compared before any further pair filtering. Within-person SD averages each adult's individual frame SD. Both metrics test same-visit repeatability. Longitudinal tracking remains untested.

Against v24, the outline rule reduced the mean pair gap by 0.124 points (95% paired bootstrap interval for the reduction 0.019 to 0.235, holding predictions fixed). Lean MAE increased by 0.009 points (interval −0.158 to +0.173). All nine lean women had positive errors. Overall MAE increased by 0.123 (interval 0.045 to 0.197). Both v26 versions missed the lean, overall and other-women error criteria.

Ten alternate partitions of the same people gave smaller pair gaps than v24 and larger gaps than v25 every time for the outline variant. Its lean MAE averaged 2.110 versus 2.126 and 2.625 respectively. It beat v24 on lean MAE in seven partitions and lost on other women in all ten. Repeated splits reuse participants and do not establish equivalence. Removing random dropout from outline training yielded a 1.342 gap and 2.115 lean MAE on the original folds. Dropout provided no clear advantage.


## Additional checks

On 22 matched crop perturbations from six single-view photos, mean absolute drift increased from 0.713 for v24 and 0.575 for v25 to 1.079 for v26 and 1.260 with the outline rule. Two more variants had incomplete features. None of the six originals had a second view from the same visit. These cases have no individual reference measurements.

A post-hoc check kept only the regions visible across all views. In the studio, outline pair disagreement fell from 1.380 to 1.222 points, but MAE rose to 3.102 overall and 2.425 in the lean group. Both sides share information about visibility across the four frames, so this is a controlled diagnostic. The predictor still masks per frame.

See the [reproduction guide](../REPRODUCE.md#v22-through-v26) for dependencies and study order. The release excludes fitted parameters, case replays and individual records.
