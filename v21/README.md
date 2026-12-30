# V21 · Can studio augmentation improve transfer?

**The full model became less sensitive to a simulated lighting and framing change. It did not extend coverage on real field photos.** The released baseline estimator remains unchanged.

[Protocol](PROTOCOL.md) · [Aggregate metrics](results.json) · [Reproduction guide](../REPRODUCE.md#v15-through-v21)

## Real photos first

We repeated extraction on all 299 ARA images at two sizes. Every feature matched v20 within 0.000001. Eighty had reproducible upper-body geometry. A separate upper-body estimator handles these crops because they often exclude the pelvis. We did not use the published machine-generated labels or calculate individual percentages on ARA.

| ARA evaluation | V20 | V21 |
|---|---:|---:|
| Same shoulder landmarks at both sizes | 80/299 | 80/299 |
| Meets appearance requirement at both sizes | 0/299 | 0/299 |
| Highest original-size similarity | 0.863 | 0.815 |
| Minimum training similarity | 0.880 | 0.942 |
| Studio vs ARA classification AUC | 1.00 | 1.00 |

The two similarity scales use different feature spaces. Even an experimental rule allowing separate references for each of five simulated conditions recovered zero ARA cases. The earlier stress tests reproduced across 80 photos, with no new appearance passes. The control set had repeatable upper landmarks on 6/6 fronts, 0/6 side views and 7/7 social images. None passed the upper model's appearance check.

The AUC measures whether training and field photos look different to a simple classifier. The check uses within-fold image pairs. Unknown field identities preclude person-disjoint field splits. ARA is a male torso collection with no verifiable individual measurements or ages. These checks cannot establish prediction accuracy or generalization to lean women.

## Six competition images

The illustrations come from [Hulmi et al., Figure 1A](https://doi.org/10.3389/fphys.2016.00689). We re-extracted the familiar Finnish development photos and the same four alternative crops per image. On the 22 of 24 paired variants with complete features, mean absolute movement in raw scores fell from 0.92 to 0.70 points. The maximum fell from 5.06 to 2.47. Equal weighting of the six originals gave 0.94 vs 0.71 points. The average improvement depended on a few views. Three of the six had more drift with v21. Recovery direction was sensitive to crop choice.

One of six originals met the v20 torso appearance criterion and none met v21's. All six lacked two distinct views at a single stage. There were zero standard estimates from either version. No individual measured values were available. Only aggregate repeatability is reported.

## Studio accuracy and coverage

The source is the same 106 adults with one Tanita BIA reference each. V20 accepted 98 people and v21 accepted 96. In the paired table each person contributes once. MAE and bias are percentage points. Bias is estimate minus BIA.

| Group | Matched | MAE v20 → v21 | V21 bias | Paired MAE difference, 95% interval |
|---|---:|---:|---:|---:|
| All | 96 | 2.89 → 2.83 | −0.15 | −0.24 to +0.13 |
| Women | 47 | 2.54 → 2.53 | −0.06 | −0.25 to +0.24 |
| Men | 49 | 3.21 → 3.12 | −0.23 | −0.38 to +0.18 |

Overestimation persisted among women below 20% BIA. The matched subgroup was small, so the size of the apparent improvement remains uncertain.

V20's previously reported 2.96 was on 98 people. Comparing it with v21's 2.83 on 96 would conflate accuracy and rejection. Before the appearance and range checks, both versions averaged 2.96 on the 100 people with two usable captures. Absolute error fell for 48 of 96 matched people. The apparent clean-image improvement is inconclusive. Intervals resample people 4,000 times with fixed predictions. The data have been reused across experiments.

The separate upper crop model accepted 75 adults with v20 and 73 with v21. On 73 common cases, MAE fell from 4.26 to 3.90 with a paired difference interval of −0.59 to −0.10. The count below five points of error fell from 50 to 46. The lean subgroup was too small for a reliable conclusion.

## Stress test on a held-back transformation

We used one aligned frame per eligible participant before output gates. We applied a warm gamma change, a lateral lighting gradient and a scale and position shift together. These single-frame probes isolate changes in the regression after detection. They cannot measure the effect of a real camera switch or of detector failures.

| Raw diagnostic | Full model, 100 adults | Upper crop, 76 adults |
|---|---:|---:|
| Original MAE v20 → v21 | 3.41 → 3.48 | 4.40 → 4.02 |
| Transformed MAE v20 → v21 | 4.70 → 3.75 | 4.21 → 4.12 |
| Mean absolute shift v20 → v21 | 3.83 → 2.41 | 1.10 → 1.48 |
| 90th percentile shift v20 → v21 | 5.66 → 3.98 | 2.24 → 3.17 |

Full-model drift fell for 97 of 100 people. The paired mean difference was −1.42 points with a 95% interval of −1.61 to −1.24. The upper crop model became more sensitive by 0.38 points with an interval of +0.19 to +0.58. The two models should be evaluated separately.

V21 learns a linear transformation from studio-only variations, then refits the v20 regional regression and pairwise loss. It changes neither the pose detector nor the frozen RGB backbone. Artificial obstructions do not reproduce real clothing. The next useful benchmark is a same-visit phone and studio comparison on measured adults, with varied clothes, lighting and camera setup.
