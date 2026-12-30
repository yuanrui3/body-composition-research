# V23 • Can the model become steadier without losing accuracy?

Keep v21 as the comparison baseline. V23 reduced variation across frames of one recording, but it also compressed differences between people and increased mean absolute error (MAE).

[Plan fixed before evaluation](PROTOCOL.md) · [All results](results.json) · [Model](model23.py) · [Evaluation](study23.py)

## What the low measurements tell us

The choice of subgroup matters. Among 47 women, v21 overestimated the nine with **measured** BIA below 20% by 2.60 percentage points on average. The prediction-defined group was smaller and differed in membership. A prediction-time rule cannot use the measured subgroup.

As a check, keep each woman's out-of-fold v21 prediction fixed, shuffle the centered BIA residuals among women and add them back to the predictions. This makes the simulated measurement equal to the prediction on average for each woman. Reselect measured values below 20% in each simulation. Negative measurement deviations can move an observation below the cutoff and simultaneously make its prediction look high.

In 10,000 simulations, mean overestimation in the selected group averaged **3.52 points**. The middle 95% ranged from 2.29 to 4.76 points, including the observed 2.60. The fitted slope of measured BIA against prediction was 0.96 and the intercept was +0.97 points. These checks are consistent with a selection effect. They do not establish reliable calibration. The simulation assumes exchangeable residuals, allows subgroup size to vary and holds fitted predictions fixed. We have one BIA reading per adult, no separate muscle reference and no validation on competitive athletes.

## Paired results

The original five folds held out entire people. Of 106 adults, 100 had at least two matched frames and the same 96 passed the main comparisons. Every frame comes from the same visit. Numbers are percentage points. Frame SD is the mean of the within-person population standard deviations. Between-person SD uses the 96 mean predictions. The table includes the frozen v22 predictions for context.

| Model | MAE all | MAE women | MAE women measured below 20% | Frame SD | Between-person SD |
|---|---:|---:|---:|---:|---:|
| V21 | 2.83 | 2.53 | 2.60 | 1.49 | 5.05 |
| V22 | 2.89 | 2.65 | 2.08 | — | 4.92 |
| Six-region ridge | 2.87 | 2.62 | 2.77 | 1.34 | 4.69 |
| Ridge plus consistency | 2.91 | 2.73 | 2.99 | 0.85 | 4.50 |
| Ridge plus regional cosines | 2.94 | 2.69 | 2.81 | 1.48 | 4.78 |
| V23 with both additions | 2.91 | 2.74 | 2.92 | 0.92 | 4.53 |
| Geometry control plus consistency | 2.77 | 2.69 | 2.98 | 0.87 | 4.66 |

V23 retained 90% of between-person spread, below the 95% requirement. Frame SD fell 39%. On the 100 complete adults, simulated light and framing drift fell from 2.41 to 1.92 points. The paired MAE difference versus v21 was +0.08 points with a descriptive 95% interval of −0.10 to +0.26. The geometry control differed by −0.07 points (−0.30 to +0.16). These intervals use 4,000 participant resamples with fixed predictions. This cohort has been used repeatedly for development.

## What the added features contributed

Claude Opus 5.6 Extra reviewed an aggregate-only description. Its review highlighted outcome selection, the redundancy of linear regional contrasts given concatenated regions, and the value of geometry and shuffled controls. We implemented a fixed-penalty experiment locally to avoid choosing hyperparameters on this cohort.

V23 retained six separate embedding blocks and added 15 pairwise cosines. Adding the cosines under the consistency penalty changed MAE by +0.004 points and beat only 83 of 99 shuffled controls. In a smaller model with the six regions averaged together, adding eight training-only principal components of region deviations changed MAE by +0.053 and beat 62 of 99 shuffles. Neither beat its geometry control. There is no evidence here that these regional relationships independently identify muscularity or improve prediction.

No social media or competition images entered this experiment. Changes in same-visit variation cannot establish accuracy for real changes, other lighting or new camera setups. No new field estimates were generated.

See the [reproduction guide](../REPRODUCE.md#v22-through-v26) for dependencies and study order. The release excludes fitted parameters, case replays and individual records.
