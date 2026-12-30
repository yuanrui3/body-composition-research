# v17 · Learning from multiple shape measurements

The neural model did not meet the [adoption criteria](PROTOCOL.md). The existing v15 model remains the partial-video estimator.

| Test | Adults / 106 | Matched trials / offered | v15 | Ridge on v17 inputs | v17 without transfer | v17 |
|---|---:|---:|---:|---:|---:|---:|
| All supported full frames | 97 | 97 / 106 | 3.534 | 3.586 | 3.601 | 3.541 |
| Simulated rotation and occlusion | 100 | 3,052 / 3,392 | 3.871 | 4.069 | 4.123 | 4.004 |
| Two frames, three repeated bands, simulated | 100 | 2,591 / 3,392 | 4.072 | 4.199 | 4.274 | 4.130 |

Errors are mean absolute differences in Tanita BIA percentage points. Each adult has equal weight. All views, crops and simulation trials from an adult share a fold. In the primary comparison v17 helped 52 of 97 people over v15. The mean change was +0.007 points with a 95% paired interval of −0.354 to +0.355. The 0.045-point improvement over the matched ridge fit fell short of 0.20. Predicted variance also gave a worse Gaussian negative log likelihood than constant residual variance from the ridge training fit (3.001 vs 2.984, lower is better). Do not interpret the learned variance as personal uncertainty.

## How it works

* Pretrain an eight-unit tanh encoder on 4,356 frontal masks from 1,603 BodyM training adults. Learn to predict four side widths from six frontal bands and their visibility flags. Use complete and randomly masked views with equal total weight per adult. The auxiliary task uses no fat labels.
* Transfer the frozen encoder to the six v15 torso bands. The bands approximate the same vertical region using different anchors. Separate standardization reduces scaling differences but cannot remove arm, clothing or landmark errors.
* On 106 studio subjects, fit an eight-unit nonlinear regressor on mean view features, with a linear skip connection and two outputs for mean and log variance. Train with all 42 subsets of three to six bands and give complete profiles half the weight. Silhouette training uses 1,858 cached full and crop observations. Evaluation uses full frames only with v15 support checks, one sample per timestamp, and the original five person folds.
* The [v15 simulations](../v15/README.md) model projection and missing widths under fixed assumptions. Their thousands of trials share 100 scored subjects. They do not validate an Instagram correction.

The [results](results.json) contain paired intervals from 4,000 adult resamples of fixed held-out errors. They omit refit uncertainty. See [v18](../v18/README.md) for a comparison using identical timestamps.

See the [reproduction guide](../REPRODUCE.md#v15-through-v21) for dependencies and local training. Fitted artifacts from these studies are excluded.
