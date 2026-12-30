# V24 • Preserve the v22 correction while reducing sensitivity to pose

The original five person folds and ten additional seeds 2200–2209 are frozen. Keep v21 projection, six separate regions, ranked regression and all support checks. In the base regression add the equally weighted mean within-person variance across observed frames of each visit. Set its coefficient relative to prediction MSE to 0.25, one quarter of v23. Keep v22 cross-fitted residual learning with a two-point cap and triple training weight for women measured below 20% BIA. Refit the base including projection in every inner fold. Exclude the extra cosines from v23. Never use sex or BIA for prediction.

Compare to v22 (zero penalty) and the weak penalty without correction. Include original v21 and v23 results, verify stored per-person predictions and count coverage. Use the same v21 accepted adults and inspect all complete adults before gating. Report paired bootstrap differences, subgroup errors, within-visit frame SD, between-person SD, and held-out simulated lighting and framing movement. Check alternate splits against v22. Do not treat re-splits as independent replication.

For this experiment, require at least 10% lower within-person SD, at least 95% retained between-person SD, no loss of accepted cases and no more than 0.10 points of MAE deterioration versus v22 overall, for women below 20%, or for other women. Also check for degradation vs v21 in other women. These are exploratory tolerances. No automatic deployment.

Separate field checks use the same inputs across versions. Keep unsupported scores private and exclude field data from fitting.

Keep the field assessment inconclusive if the appearance or view requirement fails. Flag timing shifts over two points or a central 90% four-frame spread wider than four points as unstable even if supported. These are diagnostic thresholds, not validation. No field measurements exist. Do not select on a desired answer, lower the gates or train on case scores.
